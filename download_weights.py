import os
import urllib.request

# Corrected URLs based on their exact GitHub release tags
models = [
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", "backend/weights/RealESRGAN_x4plus.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth", "backend/weights/RealESRGAN_x2plus.pth"),
    ("https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth", "backend/weights/GFPGANv1.4.pth"),
    ("https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth", "backend/weights/GFPGANv1.3.pth"),
    ("https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth", "backend/weights/codeformer.pth"),
    ("https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth", "backend/weights/facelib/detection_Resnet50_Final.pth")
]

# Tell GitHub we are a standard browser to avoid getting blocked
opener = urllib.request.build_opener()
opener.addheaders = [('User-agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
urllib.request.install_opener(opener)

print("Starting model downloads. This might take a few minutes depending on your internet speed...\n")

for url, filepath in models:
    # Ensure the directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    if os.path.exists(filepath):
        print(f"✅ Already exists: {os.path.basename(filepath)}")
    else:
        print(f"⬇️ Downloading: {os.path.basename(filepath)}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print("   Done!")
        except Exception as e:
            print(f"   ❌ Error downloading {os.path.basename(filepath)}: {e}")

print("\n🎉 Download process finished!")