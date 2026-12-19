import os
import re
import sys
import json
import torch
import numpy as np
from datetime import datetime

from loggers.exp_logger import ExperimentLogger


class Logger(ExperimentLogger):
    """Characterizes a disk logger"""

    def __init__(self, log_path, exp_name, begin_time=None):
        super(Logger, self).__init__(log_path, exp_name, begin_time)

        self.begin_time_str = self.begin_time.strftime("%Y-%m-%d-%H-%M")

        # Duplicate standard outputs
        sys.stdout = FileOutputDuplicator(sys.stdout,
                                          os.path.join(self.exp_path, 'stdout-{}.txt'.format(self.begin_time_str)), 'w')
        sys.stderr = FileOutputDuplicator(sys.stderr,
                                          os.path.join(self.exp_path, 'stderr-{}.txt'.format(self.begin_time_str)), 'w')

        # Raw log file
        self.raw_log_file = open(os.path.join(self.exp_path, "raw_log-{}.txt".format(self.begin_time_str)), 'a')

    def log_scalar(self, task, iter, name, value, group=None, curtime=None):
        if curtime is None:
            curtime = datetime.now()

        # Raw dump
        entry = {"task": task, "iter": iter, "name": name, "value": value, "group": group,
                 "time": curtime.strftime("%Y-%m-%d-%H-%M")}
        self.raw_log_file.write(json.dumps(entry, sort_keys=True) + "\n")
        self.raw_log_file.flush()

    def log_args(self, args):
        with open(os.path.join(self.exp_path, 'args-{}.txt'.format(self.begin_time_str)), 'w') as f:
            json.dump(args if isinstance(args, dict) else args.__dict__, f, separators=(',\n', ' : '), sort_keys=True)

    def log_result(self, array, name, step):
        if array.ndim <= 1:
            array = array[None]
        np.savetxt(os.path.join(self.exp_path, 'results', '{}-{}.txt'.format(name, self.begin_time_str)),
                   array, '%.6f', delimiter='\t')

    def log_figure(self, name, iter, figure, curtime=None):
        curtime = datetime.now()
        figure.savefig(os.path.join(self.exp_path, 'figures',
                                    '{}_{}-{}.png'.format(name, iter, curtime.strftime("%Y-%m-%d-%H-%M-%S"))))
        figure.savefig(os.path.join(self.exp_path, 'figures',
                                    '{}_{}-{}.pdf'.format(name, iter, curtime.strftime("%Y-%m-%d-%H-%M-%S"))))

    def save_model(self, state_dict, task, keep_old=False):
        """Save task{task}.ckpt and keep only it: older task checkpoints are removed (disk quota), unless keep_old
        (trainer checkpoint_count > 0). Written to a temp file first, so a crash mid-save never leaves us without a
        valid checkpoint."""
        models_dir = os.path.join(self.exp_path, "models")
        path = os.path.join(models_dir, "task{}.ckpt".format(task))
        torch.save(state_dict, path + ".tmp")
        os.replace(path + ".tmp", path)
        if keep_old:
            return
        for fname in os.listdir(models_dir):
            m = re.fullmatch(r"task(\d+)\.ckpt", fname)
            if m and int(m.group(1)) < task:
                os.remove(os.path.join(models_dir, fname))

    def __del__(self):
        self.raw_log_file.close()


class FileOutputDuplicator(object):
    def __init__(self, duplicate, fname, mode):
        self.file = open(fname, mode, encoding='utf-8')
        self.duplicate = duplicate
        if hasattr(self.duplicate, 'reconfigure'):
            self.duplicate.reconfigure(errors='replace')

    def __del__(self):
        self.file.close()

    def write(self, data):
        self.file.write(data)
        self.duplicate.write(data)

    def flush(self):
        self.file.flush()
