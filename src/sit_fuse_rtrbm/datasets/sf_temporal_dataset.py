"""
Temporal extension of SFDataset for sequence/time-series data.
Modeled on sit_fuse.datasets.sf_dataset.SFDataset's vector-based path
(init_from_array / read_data_preprocessed), with spatial windowing
replaced by causal temporal windowing.
"""
import numpy as np
import torch


class SFTemporalDataset(torch.utils.data.Dataset):
    def __init__(self):
        pass

    def init_from_array(self, data, targets, seq_len, scaler=None,
                        transform=None, subset_training=-1,
                        stratify_data=None, do_shuffle=True):
        self.data = data
        self.targets = targets
        self.seq_len = seq_len
        self.scaler = scaler
        self.scale = scaler is not None
        self.transform = transform
        self.subset_training = subset_training
        self.stratify_data = stratify_data
        self.do_shuffle = do_shuffle

        self.__make_sequences__()

    def read_data_preprocessed(self, data_filename, indices_filename,
                               seq_len, scaler=None, subset_training=-1,
                               stratify_data=None, do_shuffle=True):
        data = np.load(data_filename, allow_pickle=True)
        targets = np.load(indices_filename, allow_pickle=True)
        self.init_from_array(data, targets, seq_len, scaler=scaler,
                             subset_training=subset_training,
                             stratify_data=stratify_data,
                             do_shuffle=do_shuffle)

    def read_and_preprocess_data(self, filenames, seq_len, scaler=None,
                                 transform=None, subset_training=-1,
                                 stratify_data=None, do_shuffle=True):
        self.filenames = filenames
        self.seq_len = seq_len
        self.scaler = scaler
        self.scale = scaler is not None
        self.transform = transform
        self.subset_training = subset_training
        self.stratify_data = stratify_data
        self.do_shuffle = do_shuffle

        all_sequences = []
        all_targets = []

        for trial_idx, fname in enumerate(filenames):
            trial_data = np.load(fname, allow_pickle=True).astype(np.float32)

            n_timesteps = trial_data.shape[0]
            if n_timesteps < seq_len:
                print(
                    f"WARNING: trial {trial_idx} ({fname}) has only "
                    f"{n_timesteps} timesteps, less than seq_len="
                    f"{seq_len}. Skipping this trial entirely."
                )
                continue

            trial_targets = np.array(
                [(trial_idx, t) for t in range(n_timesteps)]
            )

            sequences, seq_targets = self.__window_single_trial__(
                trial_data, trial_targets, seq_len
            )
            all_sequences.append(sequences)
            all_targets.append(seq_targets)

        if len(all_sequences) == 0:
            raise ValueError(
                "No trial had enough timesteps to produce a single "
                f"sequence of length seq_len={seq_len}."
            )

        sequences = np.concatenate(all_sequences, axis=0)
        seq_targets = np.concatenate(all_targets, axis=0)

        if self.do_shuffle:
            order = np.random.permutation(len(sequences))
            sequences = sequences[order]
            seq_targets = seq_targets[order]

        sequences, seq_targets = self.__subset_sequences__(
            sequences, seq_targets)

        self.data_full = sequences
        self.targets_full = seq_targets

    def __subset_sequences__(self, sequences, seq_targets):
        """
        Internal. Applies subset_training / stratify_data to an already-
        built pool of sequences, shared by both the single-trial and
        multi-trial paths.
        """
        if self.subset_training is None or self.subset_training <= 0:
            return sequences, seq_targets

        if self.subset_training >= len(sequences):
            # Nothing to subset -- requested size already covers (or
            # exceeds) what we have.
            return sequences, seq_targets

        if self.stratify_data is not None and self.stratify_data.get("kmeans"):
            raise NotImplementedError(
            )

        indices = np.random.choice(
            len(sequences), size=self.subset_training, replace=False
        )
        return sequences[indices], seq_targets[indices]

    @staticmethod
    def __window_single_trial__(data, targets, seq_len):
        n_timesteps, n_features = data.shape
        n_sequences = n_timesteps - seq_len + 1

        sequences = np.zeros((n_sequences, seq_len, n_features),
                             dtype=np.float32)
        seq_targets = []

        for i in range(n_sequences):
            sequences[i] = data[i:i + seq_len]
            seq_targets.append(targets[i + seq_len - 1])

        return sequences, np.array(seq_targets)

    def __make_sequences__(self):
        n_timesteps, n_features = self.data.shape

        if n_timesteps < self.seq_len:
            raise ValueError(
                f"seq_len ({self.seq_len}) exceeds available timesteps "
                f"({n_timesteps})"
            )

        sequences, seq_targets = self.__window_single_trial__(
            self.data, self.targets, self.seq_len
        )

        if self.do_shuffle:
            order = np.random.permutation(len(sequences))
            sequences = sequences[order]
            seq_targets = seq_targets[order]

        sequences, seq_targets = self.__subset_sequences__(
            sequences, seq_targets)

        self.data_full = sequences
        self.targets_full = seq_targets

    def __len__(self):
        return len(self.data_full)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        sample = self.data_full[idx]
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, self.targets_full[idx]
