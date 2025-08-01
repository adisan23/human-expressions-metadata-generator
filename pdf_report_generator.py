def generate_emotion_pdf(metadata, frame_output_dir, video_title):
    from fpdf import FPDF
    from PIL import Image
    import os

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    frame_person_map = {
        f"{entry['frame']}_person{entry['person num']}": entry
        for entry in metadata
    }

    for key in sorted(frame_person_map.keys(), key=lambda k: (int(k.split('_')[0]), int(k.split('person')[-1]))):
        image_file = f"{key}.jpg"
        image_path = os.path.join(frame_output_dir, image_file)

        if not os.path.exists(image_path):
            continue

        entry = frame_person_map[key]
        emotions = ", ".join(entry.get("emotions", []))

        try:
            img = Image.open(image_path)
            img_w, img_h = img.size
        except Exception as e:
            print(f"Failed to open image {image_file}: {e}")
            continue

        max_w, max_h = 180, 180
        ratio = min(max_w / img_w, max_h / img_h)
        w, h = img_w * ratio, img_h * ratio
        x = (210 - w) / 2
        y = 40

        pdf.add_page()
        pdf.image(image_path, x=x, y=y, w=w, h=h)
        pdf.set_y(y + h + 10)
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 10,
            f"File: {image_file}\nFrame: {entry['frame']}\nTimestamp: {entry['timestamp']}\nEmotions: {emotions}",
            align="C"
        )

    output_filename = f"{video_title}_emotion_report.pdf"
    output_path = os.path.join(frame_output_dir, output_filename)
    pdf.output(output_path)
    print(f"[PDF] Report saved to: {output_path}")
