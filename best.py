import cv2
import time
import serial
import threading
from ultralytics import YOLO
from enum import Enum
import numpy as np
import csv

# -----------------------------
# CONFIGURAÇÃO SERIAL
# -----------------------------
PORTA = "COM3"
BAUD = 9600

# -----------------------------
# CONFIGURAÇÃO DE MODO RÁPIDO
# -----------------------------
MODO_RAPIDO = True
if MODO_RAPIDO:
    PASSO_SERVO = 2
    DELAY_SERVO = 0.001
    TEMPO_SOBRE_OBJETO = 0.4
else:
    PASSO_SERVO = 1
    DELAY_SERVO = 0.03
    TEMPO_SOBRE_OBJETO = 1.5

# -----------------------------
# ESTADOS DO ROBÔ
# -----------------------------
class EstadoRobo(Enum):
    BUSCANDO = 1
    ESPERANDO_ULTRASSOM = 2
    DESCENDO = 3
    FINALIZADO = 4

estado_atual = EstadoRobo.BUSCANDO

# -----------------------------
# COMUNICAÇÃO SERIAL
# -----------------------------
try:
    ser = serial.Serial(PORTA, BAUD, timeout=1)
    time.sleep(2)
    print(f"✅ Conectado ao Arduino na porta {PORTA}")
except Exception as e:
    print(f"❌ Erro ao conectar: {e}")
    ser = None

def enviar_comando(cmd, delay=0.015):
    if ser:
        try:
            ser.write((cmd + "\n").encode())
            time.sleep(delay)
            return ser.readline().decode(errors="ignore").strip()
        except Exception as e:
            print(f"⚠️ Erro ao enviar comando: {e}")
    return None

def ler_distancia_ultrassonica():
    resposta = enviar_comando("DIST", delay=0.05)
    if resposta:
        try:
            partes = resposta.replace(",", ".").split()
            for parte in partes:
                if parte.replace('.', '', 1).isdigit():
                    return float(parte)
        except:
            return None
    return None

# -----------------------------
# CÂMERA
# -----------------------------
def abrir_camera_logitech():
    print("🎥 Abrindo câmera Logitech...")
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("❌ Nenhuma câmera encontrada.")
    print(f"✅ Câmera aberta ({int(cap.get(3))}x{int(cap.get(4))})")
    return cap

# -----------------------------
# YOLOv8
# -----------------------------
print("⚙️ Carregando YOLOv8...")
model = YOLO("best.pt")
dummy = np.zeros((640, 640, 3), dtype=np.uint8)
model.predict(dummy, conf=0.55, save=False, imgsz=640, verbose=False)
print("✅ YOLO pronto!\n")

def escolher_alvo():
    print("\n=== Objetos reconhecidos ===")
    for idx, nome in model.names.items():
        print(f"{idx}: {nome}")
    while True:
        try:
            alvo_id = int(input("\nDigite o número (ID) do alvo ou -1 para sair: "))
            if alvo_id == -1:
                print("🛑 Encerrando execução...")
                cap.release()
                cv2.destroyAllWindows()
                if ser:
                    ser.close()
                exit()
            if alvo_id not in model.names:
                print("❌ ID inválido. Tente novamente.")
                continue
            print(f"🎯 Alvo selecionado: {model.names[alvo_id]}")
            return alvo_id
        except ValueError:
            print("❌ Entrada inválida. Digite um número.")

# -----------------------------
# INICIALIZAÇÃO
# -----------------------------
cap = abrir_camera_logitech()
last_result = None
lock = threading.Lock()
tempos = []

def detectar():
    global last_result
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=0.55, save=False, imgsz=640, verbose=False)
        with lock:
            last_result = results[0]

threading.Thread(target=detectar, daemon=True).start()

# -----------------------------
# ÂNGULOS E LIMITES
# -----------------------------
ANGULO_BASE_FIXO = 97
ANGULO_BRACO2_FIXO = 25
ANGULO_BRACO1_INICIAL = 150
ANGULO_BRACO1_APOS_OBJETO = 120
ANGULO_BRACO1_SOBRE_OBJETO = 160
ANGULO_BRACO1_FINAL = 100
ANGULO_BASE_ESQUERDA = 0
ANGULO_BASE_DIREITA = 180
DISTANCIA_TRIGGER = 18.0
TOLERANCIA_ULTRASSOM = 0.5
OBJETOS_METALICOS = ["coca_cola", "sardinha"]

print("\n🔄 Inicializando servos...")
angulo_base = ANGULO_BASE_FIXO
angulo_braco1 = ANGULO_BRACO1_INICIAL
enviar_comando(f"SERVO:1:{angulo_base}")
enviar_comando(f"SERVO:2:{angulo_braco1}")
enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO}")
enviar_comando("SERVO:4:90")
enviar_comando("1")
print("✅ Robô pronto!\n")

# -----------------------------
# CONFIGURAÇÕES DE VISÃO
# -----------------------------
FRAME_WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
CENTRO_TELA = FRAME_WIDTH // 2
LARGURA_ZONA = 100
PASSO_GIRO = 0.8

# -----------------------------
# LOOP PRINCIPAL
# -----------------------------
try:
    alvo_id = escolher_alvo()  # Escolha inicial do alvo

    while True:
        estado_atual = EstadoRobo.BUSCANDO
        inicio_rodada = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = frame.copy()
            objeto_detectado = False
            centro_objeto_x = None

            with lock:
                if last_result is not None:
                    annotated = last_result.plot()
                    for box in last_result.boxes:
                        if int(box.cls) == alvo_id and float(box.conf) > 0.6:
                            objeto_detectado = True
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            centro_objeto_x = int((x1 + x2) / 2)
                            break

            cv2.rectangle(
                annotated,
                (CENTRO_TELA - LARGURA_ZONA//2, 0),
                (CENTRO_TELA + LARGURA_ZONA//2, frame.shape[0]),
                (0, 255, 255), -1
            )
            if objeto_detectado:
                cv2.rectangle(
                    annotated,
                    (centro_objeto_x - LARGURA_ZONA//2, 0),
                    (centro_objeto_x + LARGURA_ZONA//2, frame.shape[0]),
                    (0, 255, 0), -1
                )

            # -----------------------------
            # LÓGICA DE MOVIMENTO PRINCIPAL
            # -----------------------------
            if estado_atual == EstadoRobo.BUSCANDO and objeto_detectado:
                zona_camera_esq = CENTRO_TELA - LARGURA_ZONA // 2
                zona_camera_dir = CENTRO_TELA + LARGURA_ZONA // 2
                zona_objeto_esq = centro_objeto_x - LARGURA_ZONA // 2
                zona_objeto_dir = centro_objeto_x + LARGURA_ZONA // 2
                tocando = not (zona_objeto_dir < zona_camera_esq or zona_objeto_esq > zona_camera_dir)

                if not tocando:
                    if centro_objeto_x < CENTRO_TELA - LARGURA_ZONA // 2:
                        angulo_base += PASSO_GIRO
                    elif centro_objeto_x > CENTRO_TELA + LARGURA_ZONA // 2:
                        angulo_base -= PASSO_GIRO
                    angulo_base = max(min(angulo_base, ANGULO_BASE_DIREITA), ANGULO_BASE_ESQUERDA)
                    enviar_comando(f"SERVO:1:{angulo_base:.2f}")
                    print(f"🔄 Ajustando... Base={angulo_base:.2f}")
                else:
                    print("✅ Zonas alinhadas — pronto para medir distância.")
                    enviar_comando(f"SERVO:2:{ANGULO_BRACO1_APOS_OBJETO}")
                    estado_atual = EstadoRobo.ESPERANDO_ULTRASSOM

            elif estado_atual == EstadoRobo.ESPERANDO_ULTRASSOM:
                distancia = ler_distancia_ultrassonica()
                if distancia is not None and abs(distancia - DISTANCIA_TRIGGER) <= TOLERANCIA_ULTRASSOM:
                    print(f"📏 Distância {distancia:.1f} cm → Descendo braço...")
                    enviar_comando(f"SERVO:2:{ANGULO_BRACO1_SOBRE_OBJETO}")
                    estado_atual = EstadoRobo.DESCENDO

            elif estado_atual == EstadoRobo.DESCENDO:
                print("⏳ Mantendo braço abaixado por 2 segundos sobre o objeto...")
                time.sleep(2)
                print("⬆️ Subindo braço...")
                enviar_comando(f"SERVO:2:{ANGULO_BRACO1_FINAL}")
                estado_atual = EstadoRobo.FINALIZADO

            elif estado_atual == EstadoRobo.FINALIZADO:
                alvo_nome = model.names[alvo_id].lower()
                destino = ANGULO_BASE_ESQUERDA if alvo_nome in OBJETOS_METALICOS else ANGULO_BASE_DIREITA
                enviar_comando(f"SERVO:1:{destino}")

                print("💨 Desligando ventosa...")
                enviar_comando("2")
                time.sleep(0.3)

                print("⚡ Raspagem rápida para soltar o objeto...")
                amplitude_base = 15
                amplitude_braco2 = 10
                reps = 5
                tempo_pulso = 0.06

                for i in range(reps):
                    enviar_comando(f"SERVO:1:{destino + amplitude_base}")
                    enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO + amplitude_braco2}")
                    time.sleep(tempo_pulso)
                    enviar_comando(f"SERVO:1:{destino - amplitude_base}")
                    enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO - amplitude_braco2}")
                    time.sleep(tempo_pulso)

                enviar_comando(f"SERVO:1:{destino}")
                enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO}")
                enviar_comando("2")
                print("✅ Objeto solto com sucesso.\n")

                print("⏳ Aguardando 5 s antes de reiniciar...")
                time.sleep(5)
                print("🔄 Retornando à posição inicial...")
                enviar_comando(f"SERVO:1:{ANGULO_BASE_FIXO}")
                enviar_comando(f"SERVO:2:{ANGULO_BRACO1_INICIAL}")
                enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO}")
                enviar_comando("1")

                duracao = time.time() - inicio_rodada
                tempos.append((model.names[alvo_id], duracao))
                print(f"⏱️ Tempo da rodada: {duracao:.2f}s")
                with open("resultados_competicao.csv", "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([model.names[alvo_id], f"{duracao:.2f}"])

                # >>> NOVO BLOCO: pede o próximo objeto <<<
                print("\n🧩 Coloque o próximo objeto para detecção.")
                time.sleep(3)
                alvo_id = escolher_alvo()
                print("🔄 Iniciando novo ciclo...\n")
                break

            # -----------------------------
            # INTERFACE E TECLAS
            # -----------------------------
            tempo_decorrido = time.time() - inicio_rodada
            cv2.putText(annotated, f"Base={angulo_base:.2f} | Tempo: {tempo_decorrido:.1f}s",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            cv2.imshow("YOLOv8 + Alinhamento", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                raise KeyboardInterrupt

            elif key == ord("r"):
                print("🔁 Reinício manual solicitado.")
                print("🔄 Retornando à posição inicial...")
                enviar_comando(f"SERVO:1:{ANGULO_BASE_FIXO}")
                enviar_comando(f"SERVO:2:{ANGULO_BRACO1_INICIAL}")
                enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO}")
                enviar_comando("1")
                time.sleep(1)
                print("✅ Robô centralizado.")
                alvo_id = escolher_alvo()
                estado_atual = EstadoRobo.BUSCANDO
                break  # Sai do loop interno e recomeça com novo alvo

except KeyboardInterrupt:
    print("\n🛑 Encerrando execução...")

finally:
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
    if tempos:
        total = sum(t for _, t in tempos)
        print("\n📊 RESUMO FINAL:")
        for nome, t in tempos:
            print(f" - {nome}: {t:.2f}s")
        print(f"🧮 Tempo total: {total:.2f}s\n")
