import io
from zipfile import ZipFile

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .data import DATA_DIR


class Images(Dataset):
    def __init__(self, rows, size, training=False, archive_name="train.zip"):
        self.rows = rows
        self.archive_name = archive_name
        self.archive = None
        ops = [transforms.Resize((size, size), antialias=True)]
        if training:
            ops.append(transforms.RandomHorizontalFlip())
        self.transform = transforms.Compose([*ops, transforms.ToTensor()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # Open lazily so Windows DataLoader workers each own a file handle.
        if self.archive is None:
            self.archive = ZipFile(DATA_DIR / self.archive_name)
        path, label = self.rows[i]
        with Image.open(io.BytesIO(self.archive.read(path))) as image:
            return self.transform(image.convert("RGB")), label
