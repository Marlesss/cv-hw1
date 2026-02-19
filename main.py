import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd


class ImageDataset(Dataset):
    def __init__(self, dataset_root, csv_filename, transform, device=torch.device('cpu'), label_to_idx=None):
        super().__init__()

        print("Reading Image Dataset...")
        self.dataset_root = dataset_root

        print("Reading dataset file paths...")
        self.img_labels = pd.read_csv(f'{dataset_root}/{csv_filename}', delimiter=',')
        self.transform = transform

        self.classes = sorted(self.img_labels['color'].unique())

        self.label_to_idx = label_to_idx
        if self.label_to_idx is None:
            self.label_to_idx = {val: idx for idx, val in enumerate(self.classes)}

        print("Image Dataset instance created!")
        self.device = device

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, index):
        label = self.img_labels.iloc[index, 0]
        img_path = self.img_labels.iloc[index, 1]
        image = Image.open(img_path)

        image_tensor = self.transform(image).to(self.device)
        image.close()
        return image_tensor, self.label_to_idx[label]
