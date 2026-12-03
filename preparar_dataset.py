import os
import shutil
import random
import xml.etree.ElementTree as ET
import kagglehub

# 1. Localiza o cache do dataset
caminho_kaggle = kagglehub.dataset_download("andrewmvd/hard-hat-detection")
pasta_imgs = os.path.join(caminho_kaggle, "images")
pasta_xmls = os.path.join(caminho_kaggle, "annotations")

# 2. Pasta final já dividida em train / val / test
base_destino = r"C:\Users\Yasmin\Documents\git\yolo-analise\dataset"
if os.path.exists(base_destino):
    shutil.rmtree(base_destino)

splits = ["train", "val", "test"]
for s in splits:
    os.makedirs(os.path.join(base_destino, s, "images"), exist_ok=True)
    os.makedirs(os.path.join(base_destino, s, "labels"), exist_ok=True)

# Mapeamento das 2 classes exigidas pela atividade
mapa_classes = {
    "helmet": 0,  # com_capacete
    "head": 1     # sem_capacete
}

todas_imagens = sorted([f for f in os.listdir(pasta_imgs) if f.endswith((".jpg", ".jpeg", ".png"))])
random.seed(42)

# Seleciona 220 imagens com objetos + 30 imagens de fundo (~12% background)
amostra_total = random.sample(todas_imagens, 250)
imagens_com_objeto = amostra_total[:220]
imagens_background = amostra_total[220:]

# Embaralha e divide 70% train (175), 20% val (50), 10% test (25)
random.shuffle(amostra_total)
divisoes = {
    "train": amostra_total[:175],
    "val": amostra_total[175:225],
    "test": amostra_total[225:]
}

for split_nome, lista_imgs in divisoes.items():
    for img_nome in lista_imgs:
        shutil.copy(
            os.path.join(pasta_imgs, img_nome),
            os.path.join(base_destino, split_nome, "images", img_nome)
        )

        txt_path = os.path.join(base_destino, split_nome, "labels", os.path.splitext(img_nome)[0] + ".txt")

        # Se for imagem de background, salva .txt vazio (padrão YOLO)
        if img_nome in imagens_background:
            with open(txt_path, "w") as f:
                f.write("")
            continue

        xml_path = os.path.join(pasta_xmls, os.path.splitext(img_nome)[0] + ".xml")
        tree = ET.parse(xml_path)
        root = tree.getroot()
        w = int(root.find("size/width").text)
        h = int(root.find("size/height").text)

        linhas_yolo = []
        for obj in root.findall("object"):
            classe = obj.find("name").text
            if classe in mapa_classes:
                class_id = mapa_classes[classe]
                box = obj.find("bndbox")
                xmin, ymin = float(box.find("xmin").text), float(box.find("ymin").text)
                xmax, ymax = float(box.find("xmax").text), float(box.find("ymax").text)

                x_center = ((xmin + xmax) / 2) / w
                y_center = ((ymin + ymax) / 2) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                linhas_yolo.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

        with open(txt_path, "w") as f:
            f.write("\n".join(linhas_yolo))

print("Dataset dividido (70/20/10) com 2 classes e background salvo em:", base_destino)