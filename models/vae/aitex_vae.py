import torch
import torch.nn as nn
import torch.nn.functional as F

DEBUG = False

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block.
    Reduces channel-wise redundancy by adaptively recalibrating feature responses.
    """
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: global average pooling
        y = self.avg_pool(x).view(b, c)
        # Excitation: fully connected bottleneck and expansion
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class AitexVAEv4(nn.Module):
    def __init__(self, in_channels=1, latent_dim=32, img_size=256, dropout_p=0.2, use_attention=False):
        """
        A VAE variant for AITEX anomaly detection.
        
        Changes from v3:
          - Strengthened decoder: maps the latent vector to a 256-channel feature map, then upsamples in 4 stages.
          - Adds an intermediate bottleneck with BatchNorm between the flattened encoder output and the latent space,
            which helps scale down the large activation values and stabilizes the KL loss.
          - Optionally adds an SE attention block at the bottleneck before decoding.
        
        Args:
            in_channels (int): Number of image channels.
            latent_dim (int): Dimensionality of the latent space.
            img_size (int): Input image size (assumed square).
            dropout_p (float): Dropout probability for the encoder layers.
            use_attention (bool): If True, add an SE attention block at the bottleneck.
        """
        super(AitexVAEv4, self).__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.use_attention = use_attention
        self.forward_count = 0

        # --- Build Encoder ---
        # Fixed architecture: in_channels -> 32 -> 64 -> 128 -> 256
        self.encoder = nn.Sequential(
            # Stage 1: in_channels -> 32
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 4: 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            nn.Flatten()  # Flatten for fully connected layers
        )

        # With 4 conv layers (stride=2 each), the spatial dimensions shrink by 16.
        self.feature_map_size = img_size // 16  # e.g., 256//16 = 16
        
        # The flattened feature map dimension: 256 * (feature_map_size^2)
        self.feature_map_dim = 256 * (self.feature_map_size ** 2)  # 256*16*16 = 65536

        # --- Intermediate Bottleneck ---
        # Reduce the huge flattened vector to a smaller representation.
        self.fc_intermediate = nn.Linear(self.feature_map_dim, 1024)
        self.bn_intermediate = nn.BatchNorm1d(1024)

        # Latent space mapping: produce mean and log variance from the 1024-dim vector.
        self.fc_mu = nn.Linear(1024, latent_dim)
        self.fc_logvar = nn.Linear(1024, latent_dim)

        # --- Build Decoder ---
        # Map latent vector to a feature map with more channels (256) to strengthen the decoder.
        self.fc_dec = nn.Linear(latent_dim, 256 * (self.feature_map_size ** 2))

        # Decoder: 4 upsampling stages using transposed convolutions.
        # Each stage doubles the spatial dimensions.
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (256, self.feature_map_size, self.feature_map_size)),
            # Optionally insert an attention block at the bottleneck:
            SEBlock(256) if self.use_attention else nn.Identity(),

            # Upsample: 256 -> 128 (16x16 -> 32x32)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            #nn.BatchNorm2d(128), # batch norm destabilizes the KL loss
            nn.ReLU(inplace=True),

            # Upsample: 128 -> 64 (32x32 -> 64x64)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            #nn.BatchNorm2d(64), # batch norm destabilizes the KL loss
            nn.ReLU(inplace=True),

            # Upsample: 64 -> 32 (64x64 -> 128x128)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            #nn.BatchNorm2d(32), # batch norm destabilizes the KL loss
            nn.ReLU(inplace=True),

            # Upsample: 32 -> in_channels (128x128 -> 256x256)
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1)
            # No final activation (like Sigmoid) here because you're using MSE/Freq losses.
        )

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: sample from N(mu, var)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        
        return mu + eps * std

    def forward(self, x):
        # Encode the input image.
        encoded = self.encoder(x)
        # Pass through the intermediate bottleneck.
        intermediate = F.relu(self.bn_intermediate(self.fc_intermediate(encoded)))
        mu = self.fc_mu(intermediate)
        logvar = self.fc_logvar(intermediate)
        logvar = torch.clamp(logvar, min=-10, max=10)
        
        if DEBUG and self.forward_count % 20 == 0:
            # Print stats every 20 forward passes.
            print("Forward pass count: {}".format(self.forward_count))
            print(f"shape of mu and logvar: {mu.shape}, {logvar.shape}")
            print("Intermediate bottleneck stats: mean={:.3f}, std={:.3f}".format(intermediate.mean().item(), intermediate.std().item()))
            print("mu stats: mean={:.3f}, std={:.3f}".format(mu.mean().item(), mu.std().item()))
            print("logvar stats: mean={:.3f}, std={:.3f}".format(logvar.mean().item(), logvar.std().item()))
            print("Latent vector stats: mean={:.3f}, std={:.3f}".format(mu.mean().item(), torch.exp(0.5 * logvar).std().item()))
        
        # Sample latent vector using the reparameterization trick.
        z = self.reparameterize(mu, logvar)

        # Decode the latent vector back to image space.
        dec_input = self.fc_dec(z)
        x_recon = self.decoder(dec_input)
        
        self.forward_count += 1
        
        return x_recon, mu, logvar


class AitexVAEv3(nn.Module):
    def __init__(self, in_channels=1, latent_dim=32, img_size=256, dropout_p=0.2):
        """
        A VAE for AITEX anomaly detection with fixed encoder and decoder configurations.
        
        Args:
            in_channels (int): Number of image channels.
            latent_dim (int): Dimensionality of the latent space.
            img_size (int): Input image size (assumed square).
            dropout_p (float): Dropout probability for the encoder layers.
        """
        super(AitexVAEv3, self).__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.img_size = img_size

        # --- Build Encoder ---
        # Fixed architecture: in_channels -> 32 -> 64 -> 128 -> 256
        self.encoder = nn.Sequential(
            # Stage 1: in_channels -> 32
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 4: 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            nn.Flatten()  # Flatten for fully connected layers
        )

        # Since we downsample 4 times (stride=2 each), the feature map size is:
        self.feature_map_size = img_size // 16 # this must be adapted if we change the encoder (img_size // (2 ** num_enc_layers))
        
        # The flattened feature map dimension: 256 * (feature_map_size^2)
        self.feature_map_dim = 256 * (self.feature_map_size ** 2) # the 256 is the final out_channels number of the last stage of the encoder

        # Latent space mapping: produce mean and log variance
        self.fc_mu = nn.Linear(self.feature_map_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_map_dim, latent_dim)

        # --- Build Decoder ---
        # Fully connected layer: latent vector -> feature map with 64 channels
        self.fc_dec = nn.Linear(latent_dim, 64 * (self.feature_map_size ** 2))

        # Fixed decoder architecture:
        # Unflatten to (64, feature_map_size, feature_map_size), then
        # Upsample using transposed convolutions: 64 -> 32 -> in_channels
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, self.feature_map_size, self.feature_map_size)), # the 64 is the first element of the decoder_channels list

            # Stage 1: Transposed convolution: 64 -> 32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=4, padding=0),
            nn.ReLU(),

            # Stage 2: Transposed convolution: 32 -> in_channels
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=4, padding=0),
            #nn.Sigmoid() # Do not use it here, it is for BCE losses and we are using MSE+Freq or Freq only
        )

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: sample from N(mu, var)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        
        return mu + eps * std

    def forward(self, x):
        # Encode the input image
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)

        # Sample latent vector using the reparameterization trick
        z = self.reparameterize(mu, logvar)

        # Decode the latent vector back to image space
        dec_input = self.fc_dec(z)
        x_recon = self.decoder(dec_input)
        
        return x_recon, mu, logvar


class AitexVAEv2(nn.Module):
    def __init__(self,
                 in_channels=1,
                 latent_dim=32,
                 img_size=256,
                 dropout_p=0.2,
                 encoder_channels=None,
                 decoder_channels=None):
        """
        A VAE for AITEX anomaly detection with configurable encoder and decoder channels.

        Args:
            in_channels (int): Number of image channels (1 for grayscale).
            latent_dim (int): Dimensionality of the latent space.
            img_size (int): Input image height/width (assumed square).
            dropout_p (float): Dropout probability in the encoder.
            encoder_channels (list): List of output channels for each encoder conv layer.
                                     Default: [32, 64, 128, 256]
            decoder_channels (list): List of channels for the decoder upsampling.
                                     The first element is the channel count after fc_dec,
                                     the intermediate layers, and the final layer must match in_channels.
                                     Default: [64, 32, in_channels]
        """
        super(AitexVAEv2, self).__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.img_size = img_size

        # Default channel configs
        if encoder_channels is None:
            encoder_channels = [32, 64, 128, 256]
        if decoder_channels is None:
            decoder_channels = [64, 32, in_channels]

        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels

        # Number of downsampling layers = len(encoder_channels).
        self.num_enc_layers = len(encoder_channels)
        # Each conv layer downsamples by a factor of 2:
        self.feature_map_size = img_size // (2 ** self.num_enc_layers)

        # --- Build Encoder ---
        encoder_layers = []
        prev_ch = in_channels
        for out_ch in encoder_channels:
            encoder_layers.append(nn.Conv2d(prev_ch, out_ch, kernel_size=3, stride=2, padding=1))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout2d(dropout_p))
            prev_ch = out_ch
        encoder_layers.append(nn.Flatten())
        self.encoder = nn.Sequential(*encoder_layers)

        # Flattened feature-map dimension
        self.feature_map_dim = encoder_channels[-1] * (self.feature_map_size ** 2)

        # Latent space
        self.fc_mu = nn.Linear(self.feature_map_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_map_dim, latent_dim)

        # --- Build Decoder ---
        # 1) Fully connected layer: latent -> feature-map
        #    The first element in decoder_channels is the # of channels after unflatten
        self.fc_dec = nn.Linear(latent_dim,
                                decoder_channels[0] * (self.feature_map_size ** 2))

        # 2) Transposed Convs
        # We'll build up a list of layers that:
        #   - Unflatten -> (decoder_channels[0], feature_map_size, feature_map_size)
        #   - For each pair of consecutive elements in decoder_channels, do ConvT
        #   - The final out_channels must match in_channels
        dec_layers = []
        dec_layers.append(
            nn.Unflatten(1, (decoder_channels[0], self.feature_map_size, self.feature_map_size))
        )

        # Example: If decoder_channels = [64, 32, 1], we want:
        #   ConvT(64->32), ReLU, ConvT(32->1), Sigmoid
        # And each ConvT does stride=2 or stride=4 to go from feature_map_size->img_size
        # You can adapt stride/padding to your preference.

        for i in range(len(decoder_channels) - 1):
            in_ch = decoder_channels[i]
            out_ch = decoder_channels[i + 1]

            # If this is not the final layer, do a ReLU after it
            is_last = (i == len(decoder_channels) - 2)

            dec_layers.append(nn.ConvTranspose2d(
                in_ch, out_ch, kernel_size=4, stride=4, padding=0
            ))
            if not is_last:
                dec_layers.append(nn.ReLU())

        dec_layers.append(nn.Sigmoid())

        self.decoder = nn.Sequential(*dec_layers)

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: sample from N(mu, var)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # Encode
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)
        # Sample latent code
        z = self.reparameterize(mu, logvar)
        # Decode
        dec_input = self.fc_dec(z)
        x_recon = self.decoder(dec_input)

        return x_recon, mu, logvar


class AitexVAE(nn.Module):
    def __init__(self, in_channels=1, latent_dim=32, img_size=256, dropout_p=0.2):
        """
        A VAE tailored for anomaly detection on grid-like AITEX patches.
        
        Parameters:
          in_channels (int): Number of image channels.
          latent_dim (int): Dimensionality of the latent space (recommended 32).
          img_size (int): Height/width of the square input image (e.g., 256).
          dropout_p (float): Dropout probability for encoder regularization.
        """
        super(AitexVAE, self).__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.img_size = img_size

        # --- Encoder: Deep & Regularized ---
        # Four convolutional layers with stride 2 for downsampling:
        # Input: 256x256 -> Output: 16x16 (256/2^4)
        self.encoder = nn.Sequential(
            # Stage 1: 256 -> 128
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 2: 128 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 3: 64 -> 32
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            # Stage 4: 32 -> 16
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout_p),

            nn.Flatten()  # Flatten for the fully-connected layers
        )

        # Calculate the spatial dimensions after the encoder.
        # For img_size=256 with 4 downsamplings, the spatial dimension is 256/16 = 16.
        self.feature_map_size = img_size // 16
        self.feature_map_dim = 256 * (self.feature_map_size ** 2)  # 256 * 16 * 16

        # --- Latent Space ---
        # Compress the high-dimensional feature map to a compact latent vector.
        self.fc_mu = nn.Linear(self.feature_map_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_map_dim, latent_dim)

        # --- Decoder: Shallow and Limited ---
        # Instead of mirroring the encoder, we map the latent vector to a lower-capacity feature map.
        # We choose to project to a feature map of shape (64, 16, 16) and then perform two upsampling stages.
        self.fc_dec = nn.Linear(latent_dim, 64 * self.feature_map_size * self.feature_map_size)

        self.decoder = nn.Sequential(
            # Reshape the linear projection to (64, 16, 16)
            nn.Unflatten(1, (64, self.feature_map_size, self.feature_map_size)),
            # Upsample from 16x16 -> 64x64
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=4, padding=0),
            nn.ReLU(),
            # Upsample from 64x64 -> 256x256
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=4, padding=0),
            nn.Sigmoid()  # Normalize outputs to [0, 1]
        )

    def reparameterize(self, mu, logvar):
        """Reparameterization trick to sample from N(mu, var)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # Encode
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)
        # Sample from latent space
        z = self.reparameterize(mu, logvar)
        # Decode
        dec_input = self.fc_dec(z)
        x_recon = self.decoder(dec_input)
        return x_recon, mu, logvar
