import os
import xml.etree.ElementTree as ET

# --- Paths ---
base_dir = r"C:\Users\harsh\OneDrive\Documents\miniproject\boat\boat_dataset_split"
ann_train = os.path.join(base_dir, "annotations", "train")
ann_val = os.path.join(base_dir, "annotations", "val")
ann_test = os.path.join(base_dir, "annotations", "test")

lbl_train = os.path.join(base_dir, "labels", "train")
lbl_val = os.path.join(base_dir, "labels", "val")
lbl_test = os.path.join(base_dir, "labels", "test")

# ✅ Ensure label folders exist
for path in [lbl_train, lbl_val, lbl_test]:
    os.makedirs(path, exist_ok=True)


def convert_annotation(xml_folder, output_folder, classes):
    """Convert Pascal VOC XML to YOLO txt format"""
    for xml_file in os.listdir(xml_folder):
        if not xml_file.endswith(".xml"):
            continue

        xml_path = os.path.join(xml_folder, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        out_path = os.path.join(output_folder, xml_file.replace(".xml", ".txt"))
        with open(out_path, "w") as out_file:
            for obj in root.iter("object"):
                cls = obj.find("name").text
                if cls not in classes:
                    continue
                cls_id = classes.index(cls)
                xmlbox = obj.find("bndbox")
                b = (
                    float(xmlbox.find("xmin").text),
                    float(xmlbox.find("ymin").text),
                    float(xmlbox.find("xmax").text),
                    float(xmlbox.find("ymax").text)
                )
                size = root.find("size")
                w = int(size.find("width").text)
                h = int(size.find("height").text)

                # Normalize coordinates
                x_center = ((b[0] + b[2]) / 2) / w
                y_center = ((b[1] + b[3]) / 2) / h
                bw = (b[2] - b[0]) / w
                bh = (b[3] - b[1]) / h

                out_file.write(f"{cls_id} {x_center} {y_center} {bw} {bh}\n")


# --- Run conversion for all splits ---
classes = ["boat"]
convert_annotation(ann_train, lbl_train, classes)
convert_annotation(ann_val, lbl_val, classes)
convert_annotation(ann_test, lbl_test, classes)

print("✅ Conversion complete! Labels created at:")
print(lbl_train)
print(lbl_val)
print(lbl_test)
