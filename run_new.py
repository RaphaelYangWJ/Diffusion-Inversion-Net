batch_size = 1
input_tensor = torch.randn(batch_size, 1, 128, 128, device=device)
timesteps = torch.randint(0, 1000, (batch_size,), device=device)
condition = torch.randn(batch_size, 6, 128, 128, device=device)
conition_2 = torch.randn(batch_size, 1, 150, device=device)
class_labels = None


model = UNet(
            in_channels=1,           # pic channels
            model_channels=128,      # basic channels
            out_channels=1,          # output channels
            num_res_blocks=2,        # num of res block for each step
            attention_resolutions=(32, 16, 8),  # Attn insertion at: 32x32, 16x16, 8x8
            channel_mult=(1, 2, 4, 8),  # channel multipliers
            num_classes=10,          # Classifier
            num_heads=8,              # num of heads
            res_cond_embed=150,
            img_cond_embed=6,
            img_cond_conv_dim_req=1,
            ).to(device)


model.eval()
with torch.no_grad():
    output = model(input_tensor, timesteps, class_labels,conition_2,condition)
print(f"Output Tensor shape: {output.shape}")
print(f"Data range: [{output.min():.3f}, {output.max():.3f}]")
print(f"Mean: {output.mean():.6f}")
print(f"Standard Deviation: {output.std():.6f}")
plt.imshow(output.cpu().numpy()[0,0,:,:])
