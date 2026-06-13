import argparse
import subprocess
import sys
import cv2
import numpy as np

YOUTUBE_URL    = "https://www.youtube.com/watch?v=DUJY5Z0TfeI"  
DEFAULT_INPUT  = "video_yt.mp4"
DEFAULT_OUTPUT = "resultado.mp4"
LINE_POSITION  = 0.50   
MIN_AREA       = 800    
MAX_AREA       = 80_000 
OFFSET         = 12     
DIST_MIN       = 60     


def download_youtube(url: str, output_path: str) -> None:
    """Baixa um vídeo do YouTube usando yt-dlp (instala automaticamente se necessário)."""
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("Instalando yt-dlp...")
        subprocess.run([sys.executable, "-m", "pip", "install", "yt-dlp"], check=True)

    print(f"\nBaixando: {url}")
    result = subprocess.run([
        "yt-dlp",
        "--no-check-certificates",
        "-f", "best[ext=mp4][height<=480]/best[ext=mp4]/best",
        "-o", output_path,
        url,
    ])
    if result.returncode != 0:
        raise RuntimeError("Falha no download. Verifique a URL e a conexão.")
    print(f"Download concluído: {output_path}\n")


def centroid(contour: np.ndarray) -> tuple[int, int]:
    """Calcula o centróide de um contorno."""
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return (0, 0)
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def process_video(input_path: str, output_path: str) -> int:
    """Processa o vídeo e retorna o total de carros contados."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir: {input_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps     = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    line_y  = int(frame_h * LINE_POSITION)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=50, detectShadows=True
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    car_count   = 0
    tracked_ids: list[tuple[int, int]] = []
    frame_num   = 0

    print(f"Resolução : {frame_w}x{frame_h}")
    print(f"FPS       : {fps:.1f}  |  Frames totais: {total}")
    print(f"Linha y   : {line_y} px  (offset ±{OFFSET})")
    print("-" * 45)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = subtractor.apply(blur)

        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,  kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        current_centroids: list[tuple[int, int]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (MIN_AREA <= area <= MAX_AREA):
                continue

            cx, cy = centroid(cnt)
            current_centroids.append((cx, cy))

            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

        for (cx, cy) in current_centroids:
            if (line_y - OFFSET) < cy < (line_y + OFFSET):
                already = any(
                    abs(cx - px) < DIST_MIN
                    for (px, py) in tracked_ids
                )
                if not already:
                    car_count += 1
                    tracked_ids.append((cx, cy))
                    print(f"  Frame {frame_num:04d} → Carro #{car_count:02d} detectado em ({cx}, {cy})")

        if len(tracked_ids) > 100:
            tracked_ids = tracked_ids[-50:]

        cv2.line(frame, (0, line_y), (frame_w, line_y), (0, 0, 255), 2)

        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, 58), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, f"Carros contados: {car_count}",
                    (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)

        writer.write(frame)

        if total and frame_num % max(1, total // 10) == 0:
            pct = frame_num / total * 100
            print(f"  [{pct:5.1f}%] frame {frame_num}/{total}")

    cap.release()
    writer.release()
    return car_count


def main() -> None:
    import os
    parser = argparse.ArgumentParser(description="Contador de carros por visão computacional")
    parser.add_argument("--url",    type=str, default=YOUTUBE_URL,   help="URL do YouTube")
    parser.add_argument("--input",  type=str, default=DEFAULT_INPUT, help="Vídeo local (pula download se existir)")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,help="Vídeo de saída")
    args = parser.parse_args()

    input_path = args.input

    if not os.path.exists(input_path):
        print(f"Arquivo '{input_path}' não encontrado. Iniciando download...")
        download_youtube(args.url, input_path)
    else:
        print(f"Usando vídeo local: {input_path}")

    total = process_video(input_path, args.output)

    print("-" * 45)
    print(f"✅  Total de carros contados : {total}")
    print(f"📹  Vídeo resultado salvo em : {args.output}")


if __name__ == "__main__":
    main()