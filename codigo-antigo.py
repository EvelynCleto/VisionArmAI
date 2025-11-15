import cv2
import time
import serial
import threading
from collections import deque
from ultralytics import YOLO
from enum import Enum

PORTA = "COM3"
BAUD = 9600

# -----------------------------
# Configuração de Modo
# -----------------------------
MODO_RAPIDO = True  # 🔄 Troque para False se quiser mais estabilidade

if MODO_RAPIDO:
    PASSO_SERVO = 2
    DELAY_SERVO = 0.002
    CONFIRMAR_FRAMES = 2
    CONFIRMAR_ULTRASSOM = 2
    TEMPO_SOBRE_OBJETO = 0.5
else:
    PASSO_SERVO = 1
    DELAY_SERVO = 0.03
    CONFIRMAR_FRAMES = 5
    CONFIRMAR_ULTRASSOM = 3
    TEMPO_SOBRE_OBJETO = 3

# -----------------------------
# Estados do Robô
# -----------------------------
class EstadoRobo(Enum):
    BUSCANDO = 1
    ESPERANDO_ULTRASSOM = 2
    DESCENDO_SOBRE_OBJETO = 3
    FINALIZADO = 4

estado_atual = EstadoRobo.BUSCANDO

# -----------------------------
# Utils
# -----------------------------
def mover_servo_suave(servo_id, angulo_atual, angulo_final, passo=PASSO_SERVO, delay=DELAY_SERVO):
    if angulo_final > angulo_atual:
        for a in range(angulo_atual, angulo_final + 1, passo):
            enviar_comando(f"SERVO:{servo_id}:{a}")
            time.sleep(delay)
    else:
        for a in range(angulo_atual, angulo_final - 1, -passo):
            enviar_comando(f"SERVO:{servo_id}:{a}")
            time.sleep(delay)
    return angulo_final

# -----------------------------
# Serial
# -----------------------------
try:
    ser = serial.Serial(PORTA, BAUD, timeout=1)
    time.sleep(2)
    print(f"✅ Conectado ao Arduino na porta {PORTA}")
except Exception as e:
    print(f"❌ Erro ao conectar: {e}")
    ser = None

def enviar_comando(cmd, delay=0.02):
    if ser:
        ser.write((cmd + "\n").encode())
        resposta = ser.readline().decode(errors="ignore").strip()
        if resposta:
            print(f"[Arduino] {cmd} -> {resposta}")
        time.sleep(delay)
        return resposta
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
# YOLO e Câmera
# -----------------------------
model = YOLO("best.pt")
print("\n=== Objetos reconhecidos ===")
for idx, nome in model.names.items():
    print(f"{idx}: {nome}")
alvo_id = int(input("\nDigite o número (ID) do alvo para capturar: "))
print(f"🎯 Alvo selecionado: {model.names[alvo_id]}")

last_result = None
lock = threading.Lock()
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Erro ao abrir câmera")
    raise SystemExit

def detectar():
    global last_result
    while True:
        ret, frame = cap.read()
        if not ret: break
        results = model.predict(frame, conf=0.55, save=False, imgsz=640, verbose=False)
        with lock: last_result = results[0]

t = threading.Thread(target=detectar, daemon=True)
t.start()

# -----------------------------
# Posições calibradas
# -----------------------------
ANGULO_BASE_FIXO = 97
ANGULO_BRACO2_FIXO = 25
ANGULO_BRACO1_INICIAL = 150   
ANGULO_BRACO1_APOS_OBJETO = 120
ANGULO_BRACO1_SOBRE_OBJETO = 160  
ANGULO_BRACO1_FINAL = 100    

DISTANCIA_TRIGGER = 18.0
TOLERANCIA_ULTRASSOM = 0.5

# ângulos da base para descarte → extremos
ANGULO_BASE_ESQUERDA = 0
ANGULO_BASE_DIREITA = 180

# -----------------------------
# Lista de objetos metálicos
# -----------------------------
OBJETOS_METALICOS = ["coca_cola", "sardinha"]

# -----------------------------
# Inicialização
# -----------------------------
print("\n🔄 Inicializando robô...")
angulo_base = ANGULO_BASE_FIXO
angulo_braco1 = ANGULO_BRACO1_INICIAL
enviar_comando(f"SERVO:1:{ANGULO_BASE_FIXO}")        # base no centro
enviar_comando(f"SERVO:2:{ANGULO_BRACO1_INICIAL}")   # braço1 inicia em 150°
enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO}")      # braço2 fixo em 25°
enviar_comando("SERVO:4:90")                         # outro servo fixo
enviar_comando("1")                                  # ventosa ligada SEMPRE
print("✅ Robô pronto\n")

# -----------------------------
# Controle de confirmações
# -----------------------------
confirmacoes_objeto = 0
leituras_validas = 0

# -----------------------------
# Loop Principal
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret: break

    annotated_frame = frame.copy()
    objeto_detectado = False

    with lock:
        if last_result is not None:
            annotated_frame = last_result.plot()
            for box in last_result.boxes:
                if int(box.cls) == alvo_id and float(box.conf) > 0.6:
                    objeto_detectado = True
                    break

    # -----------------------------
    # FSM
    # -----------------------------
    if estado_atual == EstadoRobo.BUSCANDO:
        if objeto_detectado:
            confirmacoes_objeto += 1
            if confirmacoes_objeto >= CONFIRMAR_FRAMES:
                print("🎯 Objeto confirmado! -> Subindo braço1 para 140°")
                angulo_braco1 = mover_servo_suave(2, angulo_braco1, ANGULO_BRACO1_APOS_OBJETO)
                estado_atual = EstadoRobo.ESPERANDO_ULTRASSOM
                confirmacoes_objeto = 0
        else:
            confirmacoes_objeto = 0

    elif estado_atual == EstadoRobo.ESPERANDO_ULTRASSOM:
        distancia = ler_distancia_ultrassonica()
        if distancia is not None:
            print(f"📏 Distância ultrassom: {distancia:.1f} cm")
            if abs(distancia - DISTANCIA_TRIGGER) <= TOLERANCIA_ULTRASSOM:
                leituras_validas += 1
                if leituras_validas >= CONFIRMAR_ULTRASSOM:
                    print("⚡ Distância confirmada! Descendo braço1 para 160°")
                    angulo_braco1 = mover_servo_suave(2, angulo_braco1, ANGULO_BRACO1_SOBRE_OBJETO)
                    estado_atual = EstadoRobo.DESCENDO_SOBRE_OBJETO
                    leituras_validas = 0
            else:
                leituras_validas = 0

    elif estado_atual == EstadoRobo.DESCENDO_SOBRE_OBJETO:
        print(f"⏳ Aguardando {TEMPO_SOBRE_OBJETO} segundos sobre o objeto...")
        time.sleep(TEMPO_SOBRE_OBJETO)
        print("⬆️ Subindo braço1 para 100°")
        angulo_braco1 = mover_servo_suave(2, angulo_braco1, ANGULO_BRACO1_FINAL)
        estado_atual = EstadoRobo.FINALIZADO

    elif estado_atual == EstadoRobo.FINALIZADO:
        print("✅ Sequência concluída com sucesso!")

        alvo_nome = model.names[alvo_id].lower()
        if alvo_nome in OBJETOS_METALICOS:
            print(f"🧲 {alvo_nome} é METÁLICO → Girando base para ESQUERDA (0°)")
            mover_servo_suave(1, angulo_base, ANGULO_BASE_ESQUERDA)
            destino = "ESQUERDA (0°)"
            tipo = "METÁLICO"
        else:
            print(f"📦 {alvo_nome} é NÃO METÁLICO → Girando base para DIREITA (180°)")
            mover_servo_suave(1, angulo_base, ANGULO_BASE_DIREITA)
            destino = "DIREITA (180°)"
            tipo = "NÃO METÁLICO"

        # solta o objeto
        enviar_comando("2")  # ventosa desligada
        print(f"🛑 Ventosa desligada após posicionar {alvo_nome}")
        time.sleep(1)

        # -----------------------------
        # 🔎 RELATÓRIO PROFISSIONAL
        # -----------------------------
        print("\n================ RELATÓRIO DE OPERAÇÃO ================")
        print(f"📌 Objeto identificado  : {alvo_nome.upper()}")
        print(f"⚙️  Classificação        : {tipo}")
        print(f"📍 Destino              : {destino}")
        print("✅ Status               : DESCARTE REALIZADO COM SUCESSO")
        print("========================================================\n")

        # volta posição inicial FORÇANDO SEMPRE O CENTRO
        print("🔄 Voltando para posição inicial...")
        enviar_comando(f"SERVO:1:{ANGULO_BASE_FIXO}")   # força 90°
        angulo_base = ANGULO_BASE_FIXO                  # reseta variável
        angulo_braco1 = mover_servo_suave(2, angulo_braco1, ANGULO_BRACO1_INICIAL)
        enviar_comando(f"SERVO:3:{ANGULO_BRACO2_FIXO}")
        enviar_comando("SERVO:4:90")
        time.sleep(1)

        # liga ventosa de novo
        enviar_comando("1")
        print("✅ Ventosa religada, pronto para novo ciclo!")

        # pergunta próximo alvo
        print("\n=== Objetos reconhecidos ===")
        for idx, nome in model.names.items():
            print(f"{idx}: {nome}")
        alvo_id = int(input("\nDigite o número (ID) do alvo para capturar: "))
        if alvo_id < 0:
            print("🛑 Encerrando execução pelo usuário...")
            break
        print(f"🎯 Novo alvo selecionado: {model.names[alvo_id]}")

        # resetar estado da FSM
        estado_atual = EstadoRobo.BUSCANDO

    # -----------------------------
    # UI
    # -----------------------------
    cv2.putText(
        annotated_frame,
        f"Estado: {estado_atual.name} | B1={angulo_braco1} | Base={angulo_base}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    cv2.imshow("YOLOv8 + Robô", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close()
