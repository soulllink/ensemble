import subprocess
import json
import sys

def main():
    print("=======================================")
    print("  Интерактивная Чат-сессия (BitDif)    ")
    print("  Введите 'quit' или 'exit' для выхода ")
    print("=======================================")

    while True:
        try:
            # Получаем ввод от пользователя
            user_input = input("\nВы: ").strip()

            # Проверка команд выхода
            if user_input.lower() in ['quit', 'exit']:
                print("Завершение работы чата...")
                break

            if not user_input:
                continue

            # Запуск генерации модели через cargo
            # Используем --release для значительно более быстрого инференса
            process = subprocess.run(
                ["cargo", "run", "--release", "--quiet", "--", "generate", "--text", user_input],
                capture_output=True,
                text=True,
                encoding='utf-8' # Гарантируем правильную обработку кириллицы
            )

            # Проверка на ошибки во время выполнения
            if process.returncode != 0:
                print(f"[Ошибка] Сбой при запуске модели: {process.stderr}")
                continue

            # Ожидаемый вывод от Rust - строка в формате JSON
            output_str = process.stdout.strip()

            try:
                # Парсинг JSON-ответа
                response_data = json.loads(output_str)
                full_output = response_data.get("output", "")

                # Очистка от служебного токена [END]
                clean_output = full_output.replace("[END]", "").strip()

                # Удаляем сам вопрос из сгенерированного ответа,
                # чтобы в чате отображался только новый сгенерированный текст
                if clean_output.startswith(user_input):
                    clean_output = clean_output[len(user_input):].strip()

                print(f"BitDif: {clean_output}")

            except json.JSONDecodeError:
                # Если вывод не является чистым JSON (например, смешался с логами cargo)
                print(f"BitDif (сырой вывод): {output_str}")

        except KeyboardInterrupt:
            # Обработка безопасного выхода по Ctrl+C
            print("\nЗавершение работы чата...")
            sys.exit(0)

if __name__ == "__main__":
    main()