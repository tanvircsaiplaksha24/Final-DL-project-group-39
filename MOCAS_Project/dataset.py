import numpy as np
from torch.utils.data.dataset import Dataset
import pickle
import os
from scipy import signal
import torch

############################################################################################
# This file provides basic processing script for the multimodal datasets we use. For other
# datasets, small modifications may be needed (depending on the type of the data, etc.)
############################################################################################


class Multimodal_Datasets(Dataset):
    def __init__(self, dataset_path, data='mosei_senti', split_type='train', if_align=True):
        super(Multimodal_Datasets, self).__init__()
        dataset_path = os.path.join(dataset_path, data+'.pkl'  )
        dataset = pickle.load(open(dataset_path, 'rb'))

        # These are torch tensors
        self.vision = torch.tensor(dataset[split_type]['gsr'].astype(np.float32)).cpu().detach()
        self.text = torch.tensor(dataset[split_type]['bvp'].astype(np.float32)).cpu().detach()
        self.audio = dataset[split_type]['eeg'].astype(np.float32)
        self.audio[self.audio == -np.inf] = 0
        self.audio = torch.tensor(self.audio).cpu().detach()
        self.new_model = torch.tensor(dataset[split_type]['pow'].astype(np.float32)).cpu().detach()
        self.labels = torch.tensor(dataset[split_type]['label'].astype(np.float32)).cpu().detach()

        # Note: this is STILL an numpy array
        self.meta = dataset[split_type]['id'] if 'id' in dataset[split_type].keys() else None
        #self.meta = self.meta.tolist()
        self.data = data

        self.n_modalities = 4 # vision/ text/ audio/ new_model
    def get_n_modalities(self):
        return self.n_modalities
    def get_seq_len(self):
        return self.text.shape[1], self.audio.shape[1], self.vision.shape[1],self.new_model.shape[1]
    def get_dim(self):
        return self.text.shape[2], self.audio.shape[2], self.vision.shape[2],self.new_model.shape[2]
    def get_lbl_info(self):
        # return number_of_labels, label_dim
        return self.labels.shape[1], self.labels.shape[2]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, index):
        X = (index, self.text[index], self.audio[index], self.vision[index],self.new_model[index])
        Y = self.labels[index]
        META = self.meta[index][0] #if self.meta is None else (self.meta[index][0], self.meta[index][1], self.meta[index][2])
        if self.data == 'mosi':
            META = self.meta[index][0]#, self.meta[index][1].decode('UTF-8'), self.meta[index][2].decode('UTF-8'))
        if self.data == 'iemocap':
            Y = torch.argmax(Y, dim=-1)
        return X, Y, META


class MOCASCSVSequenceDataset(Dataset):
    """Read timestamp-ordered window sequences from the generated MOCAS CSV splits.

    Each sequence stays inside one subject and one source recording. A sequence
    is included only if its window start rows are contiguous at the configured
    sampling rate and step interval.
    """

    def __init__(self, frame, features, labels, sequence_length=8, sequence_stride=1,
                 step_seconds=3.0):
        super().__init__()
        if sequence_length < 1 or sequence_stride < 1:
            raise ValueError("sequence_length and sequence_stride must be positive")
        self.features = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
        self.labels = torch.from_numpy(np.array(labels, dtype=np.int64, copy=True))
        sequence_indices = []
        endpoint_indices = []

        for _, group in frame.groupby(["subject", "source_file"], sort=False, dropna=False):
            group = group.sort_values(["window_start_row", "window_end_row"], kind="stable")
            row_ids = group.index.to_numpy(dtype=np.int64)
            starts = group["window_start_row"].to_numpy(dtype=np.float64)
            rates = group["sampling_rate"].to_numpy(dtype=np.float64)
            if len(row_ids) < sequence_length:
                continue
            sample_rate = float(np.nanmedian(rates))
            expected_row_step = max(1, int(round(float(step_seconds) * sample_rate)))
            for start in range(0, len(row_ids) - sequence_length + 1, sequence_stride):
                ids = row_ids[start:start + sequence_length]
                row_starts = starts[start:start + sequence_length]
                if np.all(np.diff(row_starts) == expected_row_step):
                    sequence_indices.append(ids)
                    endpoint_indices.append(int(ids[-1]))

        if not sequence_indices:
            raise ValueError("No contiguous sequences were found; check the CSV window rows and step interval")
        self.sequence_indices = torch.from_numpy(np.stack(sequence_indices).astype(np.int64))
        self.endpoint_indices = torch.tensor(endpoint_indices, dtype=torch.long, device='cpu')

    def __len__(self):
        return len(self.endpoint_indices)

    def __getitem__(self, index):
        row_ids = self.sequence_indices[index]
        endpoint = self.endpoint_indices[index]
        return self.features[row_ids], self.labels[endpoint]
