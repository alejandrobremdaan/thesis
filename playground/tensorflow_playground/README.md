install vscode, python 

python -m venv .venv

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.1
pip install jupyter numpy pandas matplotlib

pip install torch torchvision torchaudio
pip install jupyter numpy pandas matplotlib

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.1

¿Qué es ROCm?
- ROCm (Radeon Open Compute) es la plataforma de AMD para cómputo acelerado en GPU.
- Es el equivalente a CUDA en NVIDIA.
- Permite que frameworks como PyTorch o TensorFlow usen tu RX 9060XT para cálculos de IA (multiplicaciones de matrices, convoluciones, etc.).
👉 Sin ROCm, puedes instalar PyTorch “normal”, pero se ejecutará solo en CPU, desaprovechando tu GPU.


¿?

sudo apt update && sudo apt upgrade -y
sudo apt install wget gpg -y

# Añadir la clave de Microsoft
wget -qO- https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor > packages.microsoft.gpg
sudo install -o root -g root -m 644 packages.microsoft.gpg /usr/share/keyrings/

# Añadir el repositorio de VS Code
sudo sh -c 'echo "deb [arch=amd64 signed-by=/usr/share/keyrings/packages.microsoft.gpg] https://packages.microsoft.com/repos/vscode stable main" > /etc/apt/sources.list.d/vscode.list'

# Instalar VS Code
sudo apt update
sudo apt install code -y

wget https://repo.radeon.com/amdgpu-install/6.1.2/ubuntu/noble/amdgpu-install_6.1.60200-1_all.deb
sudo apt install ./amdgpu-install_6.1.60200-1_all.deb

sudo amdgpu-install --usecase=rocm --no-dkms -y

sudo reboot

rocminfo | grep gfx

python3 -m venv testproject
source testproject/bin/activate

pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.1
pip install jupyter numpy pandas matplotlib



import torch
print(torch.__version__)
print("GPU disponible:", torch.cuda.is_available())
print("Dispositivo:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")



I found the following from the amd official site:


docker pull rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0


docker run -it --rm \
   --device /dev/kfd \
   --device /dev/dri \
   --network=host \
   --ipc=host \
   --group-add=video \
   --cap-add=SYS_PTRACE \
   --security-opt seccomp=unconfined \
   rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0 \
   bash


////////////////////////////////////////////////////////////////

sudo apt update && sudo apt-upgrade -y

sudo reboot

sudo apt install -y linux-headers-$(uname -r) python3-venv vulkan-tools
sudo usermod -a -G render,video $LOGNAME

cd ~/Downloads

sudo apt update
wget https://repo.radeon.com/amdgpu-install/31.70/ubuntu/resolute/amdgpu-install_31.70.317000-1_all.deb
sudo apt install ./amdgpu-install_31.70.317000-1_all.deb

rm ~/Downloads/amdgpu-install_31.70.317000-1_all.deb

sudo apt install -y linux-headers-$(uname -r)
sudo usermod -a -G render,video $LOGNAME

enable "Above 4G Decoding" in BIOS

sudo amdgpu-install --usecase=rocm,graphics --gfxversion=auto
sudo reboot

rocminfo
rocminfo | grep -E "Name:|Marketing Name:"
amd-smi version
vulkaninfo --summary





mkdir -p ~/projects/pytorch-test && cd ~/projects/pytorch-test
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip


python3.14 -m venv .venv
source .venv/bin/activate


python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "torch[device-gfx1200]==2.15.0+rocm10.2.0" \
    "torchvision[device-gfx1200]==0.29.2+rocm10.2.0" \
    "torchaudio==2.11.1+rocm10.2.0"


python -c "import torch; print('PyTorch:', torch.__version__); print('HIP available:', torch.cuda.is_available()); print('HIP version:', torch.version.hip); print('Devices:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"