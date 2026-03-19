import subprocess
import json
import random
import sys

# --- КОНФИГУРАЦИЯ ---
DATASET_PATH = "generated_dataset.json"
EMBED_DIM = 64
NUM_BLOCKS = 4

# Сколько раз пройтись по ВСЕМУ датасету
GLOBAL_EPOCHS = 10
# Сколько эпох модель Rust должна выполнить для одного переданного примера
RUST_EPOCHS_PER_SAMPLE = 1

def init_network():
    """
    Инициализирует архитектуру сети перед обучением.
    """
    print(f"Инициализация сети: embed-dim={EMBED_DIM}, num-blocks={NUM_BLOCKS}...")
    try:
        subprocess.run(
            ["cargo", "run", "--", "init", "--embed-dim", str(EMBED_DIM), "--num-blocks", str(NUM_BLOCKS)],
            check=True
        )
        print("Сеть успешно инициализирована.\n")
    except subprocess.CalledProcessError as e:
        print(f"Ошибка при инициализации сети: {e}")
        sys.exit(1)

def train_network():
    """
    Загружает датасет и передает его в процесс обучения Rust.
    """
    # 1. Загрузка датасета
    try:
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        print(f"Загружено {len(dataset)} примеров из '{DATASET_PATH}'.")
    except FileNotFoundError:
        print(f"Ошибка: Файл '{DATASET_PATH}' не найден. Сначала запустите скрипт генерации данных.")
        sys.exit(1)

    # 2. Запуск процесса обучения Rust
    print("Запуск процесса обучения Rust (cargo run -- train-io)...")
    process = subprocess.Popen(
        ["cargo", "run", "--", "train-io"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True
    )

    try:
        # 3. Цикл обучения
        for epoch in range(1, GLOBAL_EPOCHS + 1):
            print(f"\n--- Глобальная эпоха {epoch}/{GLOBAL_EPOCHS} ---")

            # Перемешиваем датасет перед каждой эпохой, чтобы сеть не заучивала порядок
            random.shuffle(dataset)

            for i, item in enumerate(dataset):
                input_text = item.get("input", "")
                target_text = item.get("target", "")

                if not input_text or not target_text:
                    continue

                # Формирование полезной нагрузки
                payload = json.dumps({
                    "input": input_text,
                    "target": target_text,
                    "epochs": RUST_EPOCHS_PER_SAMPLE
                })

                # Отправка в стандартный поток ввода Rust
                process.stdin.write(payload + "\n")
                process.stdin.flush()

                # Чтение ответа от Rust
                response = process.stdout.readline()

                # Вывод прогресса каждые 100 примеров, чтобы не засорять консоль
                if (i + 1) % 100 == 0 or (i + 1) == len(dataset):
                    print(f"Пример {i+1}/{len(dataset)} | Ответ Rust: {response.strip()}")

        print("\nВсе глобальные эпохи завершены.")

    except KeyboardInterrupt:
        # Безопасное прерывание по Ctrl+C
        print("\n\n[Внимание] Обучение прервано пользователем (Ctrl+C)!")
        print("Ожидание корректного завершения процесса Rust и сохранения данных...")

    finally:
        # 4. Очистка и закрытие
        print("\nЗакрытие процесса Rust...")
        if process.stdin:
            process.stdin.close()
        process.wait()
        print("Процесс завершен. Теперь вы можете протестировать сеть!")

if __name__ == "__main__":
    init_network()
    train_network()