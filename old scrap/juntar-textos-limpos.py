import os

input_dir = "pdfs_limpos"
output_file = "dataset.txt"

with open(output_file, "w", encoding="utf-8") as out:
    for filename in sorted(os.listdir(input_dir)):
        if filename.endswith(".txt"):
            with open(os.path.join(input_dir, filename), encoding="utf-8") as f:
                out.write(f.read().strip() + "\n\n")
print("Arquivo dataset.txt criado com sucesso!")
