import torch
from safetensors.torch import load_file

# Define the file paths from your directory
safetensors_path = r"   "   #path to safetensors file
pytorch_bin_path = r"   "   #path to pytorch_model.bin file

def convert_safetensors_to_bin():
    try:
        # 1. Load the safetensors file
        print(f"Loading weights from: {safetensors_path}")
        state_dict = load_file(safetensors_path)

        # 2. Save the loaded dictionary as a standard PyTorch .bin file
        print(f"Saving weights to: {pytorch_bin_path}")
        torch.save(state_dict, pytorch_bin_path)

        print("Conversion completed successfully!")
        
    except FileNotFoundError:
        print("Error: The safetensors file was not found. Please double-check the path.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    convert_safetensors_to_bin()

    # As the training currently loads a safetensors file, we need to convert it to a pytorch_model.bin file
    # to use it with the current training script.