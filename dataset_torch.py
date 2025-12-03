import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

class DeepfakeDataset(Dataset):    def __init__(self, root_dir, transform=None, train=False):
        self.root_dir = root_dir
        self.transform = transform
        self.train = train
        
        self.real_dir = os.path.join(root_dir, "Real Images")
        self.fake_dir = os.path.join(root_dir, "Fake Images")
        
        # Ensure directories exist
        if not os.path.exists(self.real_dir) or not os.path.exists(self.fake_dir):
            raise ValueError(f"Directory not found. Please check if {root_dir} contains 'Real Images' and 'Fake Images' folders")
        
        # Get only image files and use absolute paths
        self.real_images = [os.path.abspath(os.path.join(self.real_dir, img)) 
                           for img in os.listdir(self.real_dir) 
                           if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.fake_images = [os.path.abspath(os.path.join(self.fake_dir, img)) 
                           for img in os.listdir(self.fake_dir) 
                           if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not self.real_images or not self.fake_images:
            raise ValueError("No images found in one or both directories")
        
        self.image_paths = self.real_images + self.fake_images
        self.labels = [1] * len(self.real_images) + [0] * len(self.fake_images)    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        try:
            img_path = self.image_paths[idx]
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image file not found: {img_path}")
                
            image = Image.open(img_path).convert('RGB')
            label = self.labels[idx]

            if self.transform:
                image = self.transform(image)

            return image, torch.tensor(label, dtype=torch.float32)
        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {str(e)}")
            raise

def get_data_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def load_datasets(batch_size=32):
    train_transform = get_data_transforms(train=True)
    test_transform = get_data_transforms(train=False)

    # Reduce number of workers for CPU
    num_workers = 0 if not torch.cuda.is_available() else 4
    use_pin_memory = torch.cuda.is_available()

    train_dataset = DeepfakeDataset(root_dir="Train", transform=train_transform, train=True)
    val_dataset = DeepfakeDataset(root_dir="Validate", transform=test_transform)
    test_dataset = DeepfakeDataset(root_dir="Test", transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                            num_workers=num_workers, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                          num_workers=num_workers, pin_memory=use_pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=num_workers, pin_memory=use_pin_memory)

    return train_loader, val_loader, test_loader
