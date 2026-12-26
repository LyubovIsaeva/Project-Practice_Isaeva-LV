import os
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Константы и настройки проекта
MODEL_NAME = "runs/detect/runs_trash/finetune/weights/best.pt"  # Предобученная модель YOLOv8 (легкая и быстрая версия)
INPUT_IMAGE = "data/test_waste.jpg"
OUTPUT_DIR = "output"
CRITICAL_THRESHOLD = 3     # Порог объектов для отправки тревожного оповещения

# Словарь соответствия классов COCO и типов долгоразлагаемых отходов
# В стандартном датасете COCO: 39 - bottle (бутылка), 41 - cup (стаканчик), 24 - backpack/сумка и т.д.
TARGET_WASTE_CLASSES = {
    "Aluminium foil": {"name_ru": "Фольга"},
    "Bottle cap": {"name_ru": "Крышка бутылки"},
    "Bottle": {"name_ru": "Бутылка"},
    "Broken glass": {"name_ru": "Осколки стекла"},
    "Can": {"name_ru": "Банка"},
    "Carton": {"name_ru": "Картон"},
    "Cigarette": {"name_ru": "Окурок"},
    "Cup": {"name_ru": "Стакан"},
    "Lid": {"name_ru": "Крышка"},
    "Other litter": {"name_ru": "Прочий мусор"},
    "Other plastic": {"name_ru": "Прочий пластик"},
    "Paper": {"name_ru": "Бумага"},
    "Plastic bag - wrapper": {"name_ru": "Пакет / обёртка"},
    "Plastic container": {"name_ru": "Пластиковый контейнер"},
    "Pop tab": {"name_ru": "Язычок банки"},
    "Straw": {"name_ru": "Трубочка"},
    "Styrofoam piece": {"name_ru": "Пенопласт"},
    "Unlabeled litter": {"name_ru": "Неуточнённый мусор"}
}

def setup_directories():
    """Создает необходимые директории для работы проекта, если их нет."""
    os.makedirs("data", exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def analyze_image(image_path: str, model: YOLO):
    """
    Выполняет детекцию отходов на изображении с помощью предобученной модели YOLO.
    Возвращает статистику найденных объектов и аннотированное изображение.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Изображение не найдено по пути: {image_path}. "
                                f"Пожалуйста, добавьте фото в папку data/.")

    # Запускаем инференс (распознавание) предобученной модели
    results = model(image_path, conf=0.15, device="mps")[0]
    
    # Загружаем исходное изображение для отрисовки рамок
    img = cv2.imread(image_path)
    
    # Словарь для подсчета статистики
    waste_stats = {info["name_ru"]: 0 for info in TARGET_WASTE_CLASSES.values()}
    total_detected = 0

    # Обрабатываем каждый найденный объект
    for box in results.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        # Проверяем, относится ли найденный объект к целевым видам отходов
        if class_name in TARGET_WASTE_CLASSES:
            waste_info = TARGET_WASTE_CLASSES[class_name]
            ru_name = waste_info["name_ru"]
            
            waste_stats[ru_name] += 1
            total_detected += 1

            # Получаем координаты рамки (bounding box)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Рисуем рамку и подпись на изображении
            color = (0, 0, 255)  # Красный цвет для выделения загрязнения
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} ({confidence:.2f})"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Сохраняем обработанное изображение
    output_img_path = os.path.join(OUTPUT_DIR, "detected.jpg")
    cv2.imwrite(output_img_path, img)
    
    return waste_stats, total_detected, output_img_path


def visualize_analytics(waste_stats: dict):
    """
    Строит и сохраняет диаграмму распределения найденных типов отходов
    для упрощения принятия решений экологами.
    """
    # Фильтруем только те категории, которые были найдены (> 0)
    filtered_stats = {k: v for k, v in waste_stats.items() if v > 0}
    
    if not filtered_stats:
        print("Отходы целевых категорий не обнаружены. График не построен.")
        return

    categories = list(filtered_stats.keys())
    counts = list(filtered_stats.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(categories, counts, color=['#e74c3c', '#f39c12', '#3498db', '#9b59b6'])
    
    plt.title("Аналитика обнаруженных отходов", fontsize=14, fontweight='bold')
    plt.xlabel("Категория отходов", fontsize=12)
    plt.ylabel("Количество объектов (шт.)", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Добавляем точные значения над столбцами
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.1, int(yval), ha='center', va='bottom', fontweight='bold')

    chart_path = os.path.join(OUTPUT_DIR, "analytics.png")
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] График аналитики сохранен: {chart_path}")


def check_and_alert(total_detected: int, waste_stats: dict):
    """
    Автоматизированная система оповещения о критических уровнях загрязнения.
    """
    print("\n" + "="*50)
    print("ОТЧЕТ ЭКОЛОГИЧЕСКОГО МОНИТОРИНГА")
    print("="*50)
    for category, count in waste_stats.items():
        if count > 0:
            print(f" - {category}: {count} шт.")
    print(f"Всего зафиксировано единиц отходов: {total_detected}")
    print("="*50)

    if total_detected >= CRITICAL_THRESHOLD:
        # Имитация отправки критического уведомления (в продакшене — вызов Telegram Bot API / SMTP)
        print("\n[ALERT! КРИТИЧЕСКОЕ СОБЫТИЕ]")
        print(f"Обнаружено скопление мусора ({total_detected} ед. при пороге {CRITICAL_THRESHOLD}).")
        print("Уведомление автоматически сформировано для передачи в службу экологического надзора!")
    else:
        print("\n[OK] Уровень загрязнения в пределах нормы. Экстренное реагирование не требуется.")


def main():
    """Главная точка входа в приложение."""
    print("[START] Запуск системы мониторинга отходов EcoTrash Monitor...")
    setup_directories()

    # 1. Загрузка предобученной модели машинного обучения
    print(f"[INFO] Загрузка предобученной модели {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)

    # 2. Анализ визуальных данных
    print(f"[INFO] Анализ изображения: {INPUT_IMAGE}...")
    try:
        waste_stats, total_detected, out_img = analyze_image(INPUT_IMAGE, model)
        print(f"[INFO] Изображение с разметкой сохранено: {out_img}")

        # 3. Визуализация результатов
        visualize_analytics(waste_stats)

        # 4. Проверка порогов и оповещение
        check_and_alert(total_detected, waste_stats)

    except Exception as e:
        print(f"[ERROR] Ошибка при выполнении мониторинга: {e}")


if __name__ == "__main__":
    main()