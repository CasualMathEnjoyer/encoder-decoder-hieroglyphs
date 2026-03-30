import os
import json
import pickle
import random
import numpy as np
import tensorflow as tf
import keras
from tqdm import tqdm
import time
from datetime import datetime

from keras import backend as K

from model_file_mine import *
from Utils.model_function import save_model, load_model_mine, translate, get_epochs_train_accuracy, test_gpus
from Utils.data_preparation import get_history_dict, join_dicts, get_num_epochs_dict, get_num_epochs_csv, load_cached_dict, cache_dict, create_new_class_dict, load_class_data, create_new_class_dict_testing

from visualization.plot_model_history import plot_model_history

print("[PIPELINE] - starting transform2seq")


def set_seed(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()

def save_to_json(data, filename):
    with open(filename, 'w') as json_file:
        json.dump(data, json_file, indent=4)

def run_model_pipeline(model_settings, model_compile_settings, run_settings):
    start_time = time.time()
    project_root = os.path.dirname(os.path.abspath(__file__))
    for key in ["train_in_file_name", "train_out_file_name", "val_in_file_name", "val_out_file_name", "test_in_file_name", "test_out_file_name", "finetune_source", "finetune_tgt", "custom_test_src", "custom_test_tgt"]:
        if key in run_settings and run_settings[key] and not os.path.isabs(run_settings[key]):
            run_settings[key] = os.path.normpath(os.path.join(project_root, run_settings[key]))
    if "all_models_path" in run_settings and run_settings["all_models_path"] and not os.path.isabs(run_settings["all_models_path"]):
        run_settings["all_models_path"] = os.path.normpath(os.path.join(project_root, run_settings["all_models_path"]))
    if "class_data" in run_settings and run_settings["class_data"] and not os.path.isabs(run_settings["class_data"]):
        run_settings["class_data"] = os.path.normpath(os.path.join(project_root, run_settings["class_data"]))

    all_models_path = run_settings["all_models_path"]
    model_name_short = run_settings["model_name_short"]

    model_folder_path = os.path.join(all_models_path, model_name_short)
    if not os.path.exists(model_folder_path):
        info = {'runs': 0}
    else:
        with open(os.path.join(model_folder_path, 'info.json')) as f:
            info = json.load(f)

    if not os.path.exists(model_folder_path): os.makedirs(model_folder_path)

    model_full_path = os.path.join(model_folder_path, model_name_short)
    model_best_full_path = os.path.join(model_folder_path, model_name_short + "_best")
    history_dict = f"{model_full_path}_HistoryDict"
    history_csv = os.path.join(model_folder_path, "training_history.csv")
    testing_cache_filename = model_full_path + '_TestingCache'

    if run_settings["use_random_seed"]: a = random.randrange(0, 2**32 - 1)
    else: a = run_settings["seed"]
    set_seed(a)

    runs = info['runs']

    run_settings['version'] = f'version{runs}'

    result_json_name = f"testing_{run_settings['version']}_samples_{run_settings['testing_samples']}.json"
    result_json_path = os.path.join(model_folder_path, result_json_name)

    save_to_json(model_settings, os.path.join(model_folder_path, f"model_settings_{runs}.json"))
    save_to_json(model_compile_settings, os.path.join(model_folder_path, f"model_compile_settings_{runs}.json"))
    save_to_json(run_settings, os.path.join(model_folder_path, f"run_settings_{runs}.json"))

    load_best = run_settings.get("load_best", False)

    info["runs"] += 1

    save_to_json(info, os.path.join(model_folder_path, f"info.json"))

    os.environ["KERAS_BACKEND"] = "tensorflow"
    test_gpus()

    if run_settings["new_class_dict"]: source, target, val_source, val_target = create_new_class_dict(run_settings)
    else: source, target, val_source, val_target = load_class_data(run_settings)

    old_dict = get_history_dict(history_dict, run_settings["new_model"])

    initial_epoch_dict = get_num_epochs_dict(history_dict)
    initial_epoch_csv = get_num_epochs_csv(history_csv)

    if initial_epoch_dict != 0 and initial_epoch_csv != 0:
        assert initial_epoch_dict == initial_epoch_csv, "initial_epoch_dict != initial_epoch_csv"
        initial_epoch = initial_epoch_dict
    elif initial_epoch_dict != 0:
        initial_epoch = initial_epoch_dict
    elif initial_epoch_csv != 0:
        initial_epoch = initial_epoch_csv
    else:
        initial_epoch = 0


    print("[MODEL] - starting")
    if run_settings["new_model"]: model = model_func(source.vocab_size, target.vocab_size, source.maxlen, target.maxlen, model_settings)
    elif load_best:
        print("[MODEL] - loading best model")
        model = load_model_mine(model_best_full_path)
    else:
        print("[MODEL] - loading last trained model")
        model = load_model_mine(model_full_path)

    print(f"[MODEL] - number of params = {model.count_params()}")

    if run_settings["finetune_model"]:
        extend_model_embeddings(model, source.vocab_size, target.vocab_size)
        model = adjust_output_layer(model, new_vocab_size=target.vocab_size)
        print("[MODEL] - fine-tuning preparation finished")
    else:
        print("[MODEL] - SKIPPING fine-tuning")

    model.compile(optimizer=model_compile_settings['optimizer'],
                  loss=model_compile_settings['loss'],
                  metrics=model_compile_settings['metrics'])
    print("[MODEL] - COMPILED")

    if run_settings["train"]:
        model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=f"{model_best_full_path}.keras",
            monitor='val_accuracy',
            mode='max',
            save_best_only=True)

        use_early_stopping = run_settings.get("use_early_stopping", True)
        callbacks_list = []

        csv_logger_callback = keras.callbacks.CSVLogger(history_csv, append=True)
        callbacks_list.append(csv_logger_callback)

        if use_early_stopping:
            early_stopping_patience = run_settings.get("early_stopping_patience", 5)
            early_stopping_restore_best_weights = run_settings.get("early_stopping_restore_best_weights", True)
            early_stopping_start_from_epoch = run_settings.get("early_stopping_start_from_epoch", 3)

            early_stopping_callback = keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=early_stopping_patience,
                restore_best_weights=early_stopping_restore_best_weights,
                start_from_epoch=early_stopping_start_from_epoch
            )
            callbacks_list.append(early_stopping_callback)
            print("[TRAINING] - Early stopping enabled")
        else:
            print("[TRAINING] - Early stopping disabled")

        callbacks_list.append(model_checkpoint_callback)

        print("[TRAINING] - training started")
        for i in range(run_settings["repeat"]):
            history = model.fit(
                (source.padded, target.padded), target.padded_shift_one,
                batch_size=run_settings["batch_size"],
                epochs = run_settings["epochs"],
                initial_epoch=initial_epoch,
                validation_data=((val_source.padded, val_target.padded), val_target.padded_shift_one),
                callbacks=callbacks_list)

            save_model(model, model_full_path)

            new_dict = join_dicts(old_dict, history.history)
            old_dict = new_dict
            with open(history_dict, 'wb') as file_pi:
                pickle.dump(new_dict, file_pi)

            plot_model_history(model_folder_path, model_name_short, title=model_name_short, metric="accuracy", show=False, save=True)
            plot_model_history(model_folder_path, model_name_short, title=model_name_short, metric="loss", show=False, save=True)

            K.clear_session()
        print("[TRAINING] - training finished")
    else:
        print("[TRAINING] - SKIPPING")

    if run_settings["test"]:
        test_source, test_target = create_new_class_dict_testing(run_settings, source, target)

        print("[TESTING] - starting testing")

        if load_best:
            print("[TESTING] - loading BEST model for testing")
            model = load_model_mine(model_best_full_path)
        else:
            print("[TESTING] - loading model for testing")
            model = load_model_mine(model_full_path)

        if run_settings["caching_in_testing"]:
            print("[TESTING] - CACHE ON")
            if run_settings["clear_testing_cache"]: tested_dict = {}
            else: tested_dict = load_cached_dict(testing_cache_filename)
        else:
            print("[TESTING] - CACHE OFF")

        output = []
        for j in tqdm(range(len(test_source.padded))):
            i = 1
            encoder_input = np.array([test_source.padded[j]])
            if run_settings["caching_in_testing"]:
                encoder_cache_code = tuple(encoder_input[0])
                if encoder_cache_code in tested_dict:
                    output_line = tested_dict[encoder_cache_code]
                else:
                    output_line = translate(model, encoder_input, target.maxlen)
                    tested_dict[encoder_cache_code] = output_line
            else:
                output_line = translate(model, encoder_input, target.maxlen)

            output.append(output_line)

        if run_settings["caching_in_testing"]:
            cache_dict(tested_dict, testing_cache_filename)

        from testing_s2s import test_translation, add_to_json, cut_bos_and_eos

        rev_dict = test_target.create_reverse_dict(test_target.dict_chars)
        valid = list(test_target.padded.astype(np.int32))

        dict = test_translation(output, valid, rev_dict, run_settings["sep"], run_settings["mezera"], use_custom_rules=False)

        if os.path.isfile(history_dict):
            all_epochs, training_data = get_epochs_train_accuracy(history_dict)
        else:
            all_epochs, training_data = 0, {}

        add_to_json(result_json_path, model_name_short, dict, run_settings["testing_samples"],
                    all_epochs, training_data, run_settings["keras_version"])

        predictions_strings = []
        for j in range(len(output)):
            predicted_line = cut_bos_and_eos(np.array(output[j]))
            pred_line_string = ""
            for char in predicted_line:
                pred_line_string += (rev_dict[char] + run_settings["sep"])
            predictions_strings.append(pred_line_string)

        targets_strings = []
        for j in range(len(valid)):
            valid_line = cut_bos_and_eos(valid[j])
            valid_line_string = ""
            for char in valid_line:
                valid_line_string += (rev_dict[char] + run_settings["sep"])
            targets_strings.append(valid_line_string)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        predictions_json_path = os.path.join(model_folder_path, f"predictions_{timestamp}.json")

        predictions_data = {
            "metadata": {
                "date_generated": datetime.now().isoformat(),
                "source_test_file": run_settings.get("test_in_file_name", "N/A"),
                "target_test_file": run_settings.get("test_out_file_name", "N/A"),
                "number_of_sentences": len(predictions_strings),
                "model_name": model_name_short,
                "version": run_settings.get("version", "N/A"),
                "testing_samples": run_settings.get("testing_samples", "N/A")
            },
            "metrics": dict,
            "predictions": predictions_strings,
            "targets": targets_strings
        }

        save_to_json(predictions_data, predictions_json_path)
        print(f"[TESTING] - Saved predictions to: {predictions_json_path}")

        print("[TESTING] - FINISHED")
        print(f"[TESTING] - Saved to json for model: {model_name_short}")
        print()
    else:
        print("[TESTING] - skipping testing")

    plot_model_history(model_folder_path, model_name_short, title=model_name_short, metric="accuracy", show=False, save=True)
    plot_model_history(model_folder_path, model_name_short, title=model_name_short, metric="loss", show=False, save=True)

    end_time = time.time()
    time_passed = end_time - start_time

    if "time_passed_run" not in info: info["time_passed_run"] = {}
    info["time_passed_run"][runs] = {}
    info["time_passed_run"][runs][f"sec"] = time_passed
    info["time_passed_run"][runs][f"min"] = time_passed/60
    info["time_passed_run"][runs][f"hou"] = time_passed/60/60

    save_to_json(info, os.path.join(model_folder_path, f"info.json"))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train transformer model")
    parser.add_argument("--model_settings", default="model_settings.json",
                       help="Path to model settings JSON file")
    parser.add_argument("--model_compile_settings", default="model_compile_settings.json",
                       help="Path to model compile settings JSON file")
    parser.add_argument("--run_settings", default="run_settings.json",
                       help="Path to run settings JSON file")

    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    def _path(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(project_root, p))

    with open(_path(args.model_settings), encoding="utf-8") as f:
        model_settings = json.load(f)

    with open(_path(args.model_compile_settings), encoding="utf-8") as f:
        model_compile_settings = json.load(f)

    with open(_path(args.run_settings), encoding="utf-8") as f:
        run_settings = json.load(f)

    run_settings["keras_version"] = keras.__version__

    run_model_pipeline(model_settings, model_compile_settings, run_settings)
