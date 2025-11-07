import pandas as pd
import numpy as np
import glob
import os
from scipy.fft import fft
import json
from datetime import datetime

class MotorFaultDatasetProcessor:
    """
    Класс для подготовки единого датасета диагностики неисправностей 
    асинхронных электродвигателей
    """
    
    def __init__(self, sampling_frequency=42000, startup_cut_seconds=5, 
                 window_size=8192, step_size=4096, n_harmonics=10):
        """
        Инициализация параметров обработки
        """
        self.sampling_freq = sampling_frequency
        self.startup_cut = startup_cut_seconds
        self.window_size = window_size
        self.step_size = step_size
        self.n_harmonics = n_harmonics
        
        # Словари для маппинга
        self.fault_mapping = {
            'normal': 'Нормальная работа',
            'broken_bearing': 'Повреждение подшипника',
            'broken_rotor_bar': 'Обрыв стержня ротора', 
            'imbalance_voltage': 'Дисбаланс напряжений',
            'stator_winding_short': 'Короткое замыкание обмотки статора'
        }
        
        self.power_levels = [4, 8, 15, 37, 75, 110, 150]  # кВт
        
        # Хранилище данных
        self.dataset = []
        self.metadata = []
        
    def verify_files_exist(self, data_folder="data"):
        """
        ПРОВЕРКА: Существуют ли файлы и правильно ли они называются
        ИЩЕМ ВСЕ ФАЙЛЫ - С РАСШИРЕНИЕМ И БЕЗ!
        """
        print("🔍 ПРОВЕРКА ФАЙЛОВ...")
        print(f"Папка: {os.path.abspath(data_folder)}")
        
        # Ищем ВСЕ файлы в папке (с расширением и без)
        all_files = []
        for pattern in ["*", "*.csv", "*.txt"]:
            all_files.extend(glob.glob(os.path.join(data_folder, pattern)))
        
        # Убираем дубликаты и оставляем только файлы (не папки)
        all_files = list(set([f for f in all_files if os.path.isfile(f)]))
        
        print(f"Всего файлов в папке: {len(all_files)}")
        
        if not all_files:
            print("❌ В папке нет файлов!")
            return False
        
        # Показываем все файлы
        print("\n📁 Файлы в папке:")
        for i, file_path in enumerate(all_files, 1):
            file_size = os.path.getsize(file_path) // 1024
            print(f"   {i}. {os.path.basename(file_path)} ({file_size} KB)")
        
        # Теперь проверяем, какие файлы соответствуют нашим шаблонам
        print("\n🔎 ПОИСК ФАЙЛОВ ПО ШАБЛОНАМ...")
        total_expected = len(self.power_levels) * len(self.fault_mapping)
        found_files = 0
        
        for power in self.power_levels:
            for fault_en, fault_ru in self.fault_mapping.items():
                # Ищем файлы, содержащие названия неисправностей и мощности
                pattern = f"*{fault_en}*{power}kW*"
                matching_files = []
                
                for file_path in all_files:
                    filename = os.path.basename(file_path).lower()
                    if fault_en in filename and f"{power}kw" in filename:
                        matching_files.append(file_path)
                
                if matching_files:
                    print(f"✅ {fault_en}_{power}kW: НАЙДЕН - {os.path.basename(matching_files[0])}")
                    found_files += 1
                else:
                    print(f"❌ {fault_en}_{power}kW: НЕ НАЙДЕН")
        
        print(f"\n📊 ИТОГО: {found_files}/{total_expected} файлов найдено по шаблонам")
        return found_files > 0

    def process_all_files(self, data_folder="data"):
        """
        Обработка всех файлов в указанной папке
        """
        # Сначала проверяем наличие файлов
        if not self.verify_files_exist(data_folder):
            print("❌ Файлы не найдены! Проверьте папку 'data' и названия файлов.")
            return 0
        
        print("\n🚀 Начало обработки файлов датасета...")
        
        processed_files = 0
        total_windows = 0
        
        # Получаем ВСЕ файлы в папке
        all_files = []
        for pattern in ["*", "*.csv", "*.txt"]:
            all_files.extend(glob.glob(os.path.join(data_folder, pattern)))
        all_files = list(set([f for f in all_files if os.path.isfile(f)]))
        
        for power in self.power_levels:
            for fault_en, fault_ru in self.fault_mapping.items():
                # Ищем файлы, содержащие названия неисправностей и мощности
                matching_files = []
                for file_path in all_files:
                    filename = os.path.basename(file_path).lower()
                    if fault_en in filename and f"{power}kw" in filename:
                        matching_files.append(file_path)
                
                for file_path in matching_files:
                    if os.path.exists(file_path):
                        print(f"📂 Обработка: {os.path.basename(file_path)}")
                        
                        windows_count = self.process_single_file(file_path, fault_ru)  # Убрали power_kw
                        processed_files += 1
                        total_windows += windows_count
                        
                        print(f"   ✅ Добавлено окон: {windows_count}")
        
        print(f"\n🎯 ОБРАБОТКА ЗАВЕРШЕНА:")
        print(f"   Файлов: {processed_files}")
        print(f"   Окон анализа: {total_windows}")
        print(f"   Всего записей: {len(self.dataset)}")
        
        return processed_files
    
    def process_single_file(self, file_path, fault_type):
        """
        Обработка одного файла с извлечением признаков
        УБРАЛИ power_kw из метаданных
        """
        try:
            # Загрузка данных
            df = pd.read_csv(file_path)
            
            # Проверка наличия нужных столбцов
            required_columns = ['Stator_is_a', 'Stator_is_b', 'Stator_is_c']
            if not all(col in df.columns for col in required_columns):
                print(f"   ⚠️ В файле отсутствуют нужные столбцы: {file_path}")
                print(f"   Доступные столбцы: {list(df.columns)}")
                return 0
            
            # Отсечение пускового режима
            samples_to_cut = int(self.startup_cut * self.sampling_freq)
            if len(df) <= samples_to_cut:
                print(f"   ⚠️ Файл слишком короткий: {file_path}")
                return 0
            
            steady_data = df.iloc[samples_to_cut:].copy()
            currents = steady_data[required_columns].values
            
            # Извлечение признаков через скользящее окно
            windows_processed = 0
            
            for i in range(0, len(currents) - self.window_size, self.step_size):
                window_data = currents[i:i + self.window_size]
                
                # Извлечение признаков
                features = self.extract_features(window_data)
                
                if features is not None:
                    # Добавление в датасет
                    self.dataset.append(features)
                    
                    # Метаданные ТОЛЬКО с типом неисправности
                    self.metadata.append({
                        'fault_type': fault_type,  # ТОЛЬКО КЛАСС НЕИСПРАВНОСТИ
                        'file_name': os.path.basename(file_path),
                        'window_index': windows_processed
                    })
                    
                    windows_processed += 1
            
            return windows_processed
            
        except Exception as e:
            print(f"   ❌ Ошибка обработки файла {file_path}: {e}")
            return 0
    
    def extract_features(self, current_data):
        """
        Извлечение признаков через ДПФ для трех фаз
        ТОЛЬКО 10 ГАРМОНИК - БЕЗ СТАТИСТИЧЕСКИХ ПРИЗНАКОВ
        """
        try:
            features = []
            
            for phase in range(3):  # Для каждой из 3 фаз
                signal = current_data[:, phase]
                
                # Применение ДПФ
                fft_result = fft(signal)
                fft_magnitude = np.abs(fft_result)[:len(fft_result)//2]
                frequencies = np.fft.fftfreq(len(signal), 1/self.sampling_freq)[:len(signal)//2]
                
                # Нахождение основной гармоники
                fundamental_idx = np.argmax(fft_magnitude[1:]) + 1  # Игнорируем DC компонент
                fundamental_freq = frequencies[fundamental_idx]
                fundamental_mag = fft_magnitude[fundamental_idx]
                
                # Извлечение 10 гармоник
                harmonic_features = []
                for harmonic in range(1, self.n_harmonics + 1):
                    target_freq = fundamental_freq * harmonic
                    idx = np.argmin(np.abs(frequencies - target_freq))
                    
                    if idx < len(fft_magnitude):
                        harmonic_ratio = fft_magnitude[idx] / fundamental_mag
                        harmonic_features.append(harmonic_ratio)
                    else:
                        harmonic_features.append(0.0)
                
                features.extend(harmonic_features)
                # УБРАЛИ СТАТИСТИЧЕСКИЕ ПРИЗНАКИ
            
            return np.array(features)
            
        except Exception as e:
            print(f"Ошибка извлечения признаков: {e}")
            return None
    
    def create_final_dataset(self, output_folder="output"):
        """
        Создание финального датасета
        ТОЛЬКО ГАРМОНИКИ + КЛАСС НЕИСПРАВНОСТИ
        """
        # ПРОВЕРКА: есть ли данные для сохранения
        if len(self.dataset) == 0:
            print("❌ Нет данных для сохранения! Сначала выполните process_all_files()")
            return None
        
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        # Создание DataFrame с признаками (ТОЛЬКО гармоники)
        feature_columns = []
        for phase in ['A', 'B', 'C']:
            for harmonic in range(1, self.n_harmonics + 1):
                feature_columns.append(f'Harmonic_{harmonic}_Phase_{phase}')
        
        df_features = pd.DataFrame(self.dataset, columns=feature_columns)
        
        # Добавление ТОЛЬКО типа неисправности
        df_metadata = pd.DataFrame(self.metadata)
        df_final = pd.concat([df_features, df_metadata[['fault_type']]], axis=1)  # ТОЛЬКО fault_type
        
        # Сохранение датасета
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_filename = os.path.join(output_folder, f"motor_fault_dataset_{timestamp}.csv")
        df_final.to_csv(dataset_filename, index=False)
        
        # Сохранение описания датасета
        self.save_dataset_description(output_folder, timestamp, df_final)
        
        print(f"\n💾 ДАТАСЕТ СОХРАНЕН:")
        print(f"   Файл: {dataset_filename}")
        print(f"   Размер: {df_final.shape}")
        print(f"   Признаки: {len(feature_columns)} гармоник (10 гармоник × 3 фазы)")
        print(f"   Целевая переменная: fault_type")
        
        return df_final
    
    def save_dataset_description(self, output_folder, timestamp, df):
        """
        Сохранение описания датасета для документации
        """
        # БЕЗОПАСНОЕ получение распределений
        fault_distribution = {}
        
        if 'fault_type' in df.columns:
            fault_distribution = df['fault_type'].value_counts().to_dict()
        
        description = {
            "dataset_info": {
                "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_samples": len(df),
                "total_features": len([col for col in df.columns if col.startswith('Harmonic')]),
                "n_harmonics": self.n_harmonics,
                "window_size": self.window_size,
                "step_size": self.step_size,
                "sampling_frequency": self.sampling_freq,
                "startup_cut_seconds": self.startup_cut
            },
            "fault_types_distribution": fault_distribution,
            "feature_description": {
                "harmonic_features": f"Отношения амплитуд {self.n_harmonics} гармоник к основной для каждой фазы",
                "target_variable": "Тип неисправности электродвигателя"
            },
            "processing_parameters": {
                "startup_cut": "Отсечение первых 5 секунд пускового режима",
                "window_analysis": "Анализ скользящим окном с 50% перекрытием",
                "fft_analysis": "Дискретное преобразование Фурье для выделения гармоник"
            }
        }
        
        # Сохранение JSON описания
        desc_filename = os.path.join(output_folder, f"dataset_description_{timestamp}.json")
        with open(desc_filename, 'w', encoding='utf-8') as f:
            json.dump(description, f, ensure_ascii=False, indent=2)
        
        # Сохранение отчета в TXT (для ВКР)
        report_filename = os.path.join(output_folder, f"technical_report_{timestamp}.txt")
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(self.generate_technical_report(description, df))
        
        print(f"   Описание: {desc_filename}")
        print(f"   Отчет: {report_filename}")
    
    def generate_technical_report(self, description, df):
        """
        Генерация технического отчета для ВКР
        """
        fault_dist_text = "   - Нет данных о неисправностях"
        if description['fault_types_distribution']:
            fault_dist_text = chr(10).join([f'   - {fault}: {count} образцов' 
                                          for fault, count in description['fault_types_distribution'].items()])
        
        report = f"""
ТЕХНИЧЕСКИЙ ОТЧЕТ ПО ПОДГОТОВКЕ ДАТАСЕТА
для системы диагностики неисправностей асинхронных электродвигателей

Дата создания: {description['dataset_info']['creation_date']}
Объем датасета: {description['dataset_info']['total_samples']} образцов
Количество признаков: {description['dataset_info']['total_features']}

1. МЕТОДОЛОГИЯ ПОДГОТОВКИ ДАННЫХ
--------------------------------
- Исходные данные: временные ряды токов статора трехфазных асинхронных двигателей
- Мощности двигателей: {', '.join(map(str, self.power_levels))} кВт
- Типы неисправностей: {', '.join(self.fault_mapping.values())}
- Предобработка: отсечение пускового режима ({self.startup_cut} сек)
- Метод анализа: скользящее окно ({self.window_size} сэмплов) с перекрытием 50%

2. ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ
-----------------------
2.1. Гармонический анализ (ДПФ)
   - Количество анализируемых гармоник: {self.n_harmonics}
   - Для каждой фазы вычисляются отношения амплитуд гармоник к основной
   - Учитываются гармоники с 1-й по {self.n_harmonics}-ю
   - Всего признаков: {self.n_harmonics} гармоник × 3 фазы = {self.n_harmonics * 3}

3. СТРУКТУРА ДАТАСЕТА
---------------------
Всего признаков на каждый образец: {description['dataset_info']['total_features']}
Распределение по типам неисправностей:
{fault_dist_text}

4. ПРЕДНАЗНАЧЕНИЕ
-----------------
Датасет предназначен для:
- Обучения моделей кластеризации (K-Means) для диагностики неисправностей
- Создания системы весовой классификации по кластерам
- Разработки веб-приложения для автоматической диагностики

5. ТЕХНИЧЕСКИЕ ПАРАМЕТРЫ
------------------------
- Частота дискретизации: {self.sampling_freq} Гц
- Размер окна анализа: {self.window_size} сэмплов (~{self.window_size/self.sampling_freq:.3f} сек)
- Шаг окна: {self.step_size} сэмплов
- Отсечение пуска: {self.startup_cut} сек
        """
        return report

# ИСПОЛЬЗОВАНИЕ
if __name__ == "__main__":
    # Инициализация процессора
    processor = MotorFaultDatasetProcessor(
        sampling_frequency=42000,
        startup_cut_seconds=5,
        window_size=8192,
        step_size=4096, 
        n_harmonics=10
    )
    
    # Обработка всех файлов
    processed_count = processor.process_all_files(data_folder="data")
    
    if processed_count > 0:
        # Создание финального датасета
        final_dataset = processor.create_final_dataset(output_folder="output")
        print("\n🎓 ДАТАСЕТ ГОТОВ ДЛЯ ИСПОЛЬЗОВАНИЯ В ВКР!")
        print("   Содержит: 30 признаков (10 гармоник × 3 фазы) + класс неисправности")
    else:
        print("\n❌ Не удалось обработать файлы.")