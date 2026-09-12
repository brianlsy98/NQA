import os
import json
from datetime import datetime

import absl.flags as flags
import ml_collections
import numpy as np
import wandb
from PIL import Image, ImageEnhance
import glob

import shutil

import csv


def get_csv_header(path):
    with open(path, 'r') as f:
        # Use DictReader to automatically interpret the first row as headers
        dict_reader = csv.DictReader(f)
        return dict_reader.fieldnames

class CsvLogger:

    """CSV logger for logging metrics to a CSV file."""

    def __init__(self, path):
        self.path = path
        self.header = None
        self.file = None
        self.disallowed_types = (wandb.Image, wandb.Video, wandb.Histogram)

    def log(self, row, step):
        row['step'] = step
        if self.file is None:
            self.file = open(self.path, 'w')
            if self.header is None:
                self.header = [k for k, v in row.items() if not isinstance(v, self.disallowed_types)]
                self.file.write(','.join(self.header) + '\n')
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(','.join([str(filtered_row.get(k, '')) for k in self.header]) + '\n')
        else:
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(','.join([str(filtered_row.get(k, '')) for k in self.header]) + '\n')
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()

    def save(self, dst_path):
        if self.file is not None:
            self.file.close()
            src_path = self.path
            try:
                shutil.copyfile(src_path, dst_path)
            except FileNotFoundError:
                print(f"Error: '{src_path}' not found.")
            except Exception as e:
                print(f"An error occurred: {e}")

            self.file = open(self.path, 'a')

    def restore(self, src_path):
        dst_path = self.path
        try:
            shutil.copyfile(src_path, dst_path)
        except FileNotFoundError:
            print(f"Error: '{src_path}' not found.")
        except Exception as e:
            print(f"An error occurred: {e}")
        
        self.header = get_csv_header(self.path)
        self.file = open(self.path, 'a')


def get_hash(s):
    import hashlib
    encoded_string = s.encode('utf-8')

    sha256_hash = hashlib.sha256()
    sha256_hash.update(encoded_string)
    hex_digest = sha256_hash.hexdigest()
    return hex_digest

# Flags that define a run's *scientific identity*. Only these determine the run
# hash (and therefore the output directory). Adding a new operational/logging
# flag (interval, save-cadence, video, cleanup, etc.) will NOT change the hash of
# existing runs, so `token.tk` skip / `progress.tk` resume keep matching.
#
# IMPORTANT: if you add a NEW flag that changes what is *learned* (a new training
# hyperparameter, data-selection knob, etc.), add its name here. All agent
# hyperparameters live inside the `agent` ConfigDict and are captured wholesale,
# so per-method / ablation configs are already covered.
IDENTITY_FLAGS = (
    'seed',
    'env_name',
    'offline_steps',
    'online_steps',
    'buffer_size',
    'start_training',
    'utd_ratio',
    'dataset_proportion',
    'dataset_replace_interval',
    'ogbench_dataset_dir',
    'horizon_length',
    'sparse',
    'balanced_sampling',
    'agent',
)


def _canonicalize(value):
    """Convert a flag value to a JSON-serializable, order-stable form."""
    if isinstance(value, ml_collections.ConfigDict):
        value = value.to_dict()
    if isinstance(value, dict):
        return {k: _canonicalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    return value


def get_identity_string(flag_dict):
    """Deterministic string built from the identity flags only.

    `flag_dict` is a plain dict of flag values (e.g. the output of
    `get_flag_dict()` at run time, or a loaded `flags.json`). Building the hash
    from a dict rather than from `flags.flags_into_string()` is what makes the
    hash independent of which *other* flags happen to be defined in the codebase.
    """
    identity = {k: _canonicalize(flag_dict.get(k)) for k in IDENTITY_FLAGS}
    return json.dumps(identity, sort_keys=True, default=str)


def get_exp_name(flags):
    """Return the experiment name (hash of the identity flags)."""
    return get_hash(get_identity_string(get_flag_dict()))


def get_flag_dict():
    """Return the dictionary of flags."""
    flag_dict = {k: getattr(flags.FLAGS, k) for k in flags.FLAGS if '.' not in k}
    for k in flag_dict:
        if isinstance(flag_dict[k], ml_collections.ConfigDict):
            flag_dict[k] = flag_dict[k].to_dict()
    return flag_dict


def _warn_if_wandb_auth_invalid(mode):
    if mode != 'online':
        return
    try:
        wandb.login(verify=True)
    except Exception as e:
        print(
            'WARNING: W&B online credentials could not be validated. '
            'Run .venv/bin/wandb login --relogin on this server, then restart the job. '
            f'W&B API error: {e}',
            flush=True,
        )


def setup_wandb(
    entity=None,
    project='project',
    group=None,
    tags=None,
    name=None,
    mode='online',
):
    """Set up Weights & Biases for logging."""
    _warn_if_wandb_auth_invalid(mode)
    wandb_output_dir = os.environ.get('WANDB_DIR') or os.path.join(os.getcwd(), 'wandb')
    os.makedirs(wandb_output_dir, exist_ok=True)

    if entity is None:
        entity = os.environ.get('WANDB_ENTITY')

    if tags is None:
        tags = [group] if group is not None else None

    init_kwargs = dict(
        config=get_flag_dict(),
        project=project,
        entity=entity,
        tags=tags,
        group=group,
        dir=wandb_output_dir,
        name=name,
        settings=wandb.Settings(
            start_method='thread',
            _disable_stats=False,
        ),
        mode=mode,
    )

    run = wandb.init(**init_kwargs)
    print(
        f'W&B run: entity={run.entity}, project={run.project}, id={run.id}, url={run.url}',
        flush=True,
    )
    wandb.define_metric("step")
    wandb.define_metric("*", step_metric="step")

    return run


def reshape_video(v, n_cols=None):
    """Helper function to reshape videos."""
    if v.ndim == 4:
        v = v[None,]

    _, t, h, w, c = v.shape

    if n_cols is None:
        # Set n_cols to the square root of the number of videos.
        n_cols = np.ceil(np.sqrt(v.shape[0])).astype(int)
    if v.shape[0] % n_cols != 0:
        len_addition = n_cols - v.shape[0] % n_cols
        v = np.concatenate((v, np.zeros(shape=(len_addition, t, h, w, c))), axis=0)
    n_rows = v.shape[0] // n_cols

    v = np.reshape(v, newshape=(n_rows, n_cols, t, h, w, c))
    v = np.transpose(v, axes=(2, 5, 0, 3, 1, 4))
    v = np.reshape(v, newshape=(t, c, n_rows * h, n_cols * w))

    return v


def get_wandb_video(renders=None, n_cols=None, fps=15):
    """Return a Weights & Biases video.

    It takes a list of videos and reshapes them into a single video with the specified number of columns.

    Args:
        renders: List of videos. Each video should be a numpy array of shape (t, h, w, c).
        n_cols: Number of columns for the reshaped video. If None, it is set to the square root of the number of videos.
    """
    # Pad videos to the same length.
    max_length = max([len(render) for render in renders])
    for i, render in enumerate(renders):
        assert render.dtype == np.uint8

        # Decrease brightness of the padded frames.
        final_frame = render[-1]
        final_image = Image.fromarray(final_frame)
        enhancer = ImageEnhance.Brightness(final_image)
        final_image = enhancer.enhance(0.5)
        final_frame = np.array(final_image)

        pad = np.repeat(final_frame[np.newaxis, ...], max_length - len(render), axis=0)
        renders[i] = np.concatenate([render, pad], axis=0)

        # Add borders.
        renders[i] = np.pad(renders[i], ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant', constant_values=0)
    renders = np.array(renders)  # (n, t, h, w, c)

    renders = reshape_video(renders, n_cols)  # (t, c, nr * h, nc * w)

    return wandb.Video(renders, fps=fps, format='mp4')
