import torch
import torch.nn as nn
import torchvision.models as models

class DeepfakeDetector(nn.Module):
    def __init__(self):
        super(DeepfakeDetector, self).__init__()
          # Load pretrained VGG19
        vgg19 = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.features = vgg19.features
        
        # Freeze VGG19 parameters
        for param in self.features.parameters():
            param.requires_grad = False
            
        # Calculate the output size of VGG19 features
        self.feature_size = 512 * 7 * 7  # VGG19 output for 224x224 input
        
        # LSTM layer
        self.lstm = nn.LSTM(input_size=512,
                           hidden_size=256,
                           num_layers=1,
                           batch_first=True)
        
        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Extract features using VGG16
        batch_size = x.size(0)
        features = self.features(x)
        
        # Reshape for LSTM (batch_size, sequence_length, features)
        # Convert from (batch, channels, height, width) to (batch, height*width, channels)
        features = features.view(batch_size, 512, -1).permute(0, 2, 1)
        
        # Pass through LSTM
        lstm_out, _ = self.lstm(features)
        
        # Take the last output of LSTM
        lstm_out = lstm_out[:, -1, :]
        
        # Final classification
        output = self.classifier(lstm_out)
        return output

def build_model(device):
    model = DeepfakeDetector()
    model = model.to(device)
    return model
