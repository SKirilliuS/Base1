#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <iomanip>
#include <string>
#include <numeric>
#include <fstream>

// ====================================================================
// --- МОДУЛЬ base1: ГЛОБАЛЬНЫЕ КОНСТАНТЫ И МЕТКИ ДЛЯ НЕЙРОСЕТИ -------
// ====================================================================
const int INPUT_SIZE = 9;   // Размерность нормализованного входного вектора (X)
const int HIDDEN_SIZE = 8;  // 8 нейронов скрытого слоя для расчета нелинейных связей

enum SurfaceType { HARD = 0, CLAY = 1, GRASS = 2 };
enum TacticalStyle { AGGRESSIVE_BASELINER = 0, COUNTER_PUNCHER = 1, SERVE_AND_VOLLEY = 2 };

// Текстовые маркеры осей тензора для аналитического вывода в консоль
const std::vector<std::string> FEATURE_NAMES = {
    "1. Court Surface ", "2. Court Altitude", "3. Court Hold % ",
    "4. P1 Serve Power", "5. P1 Chaos Indx", "6. P1 Plot Style",
    "7. P2 Serve Power", "8. P2 Chaos Indx", "9. P2 Plot Style"
};

// ====================================================================
// --- МОДУЛЬ base1: ЧИСТЫЕ ОПЕРЕЖАЮЩИЕ ОБЪЯВЛЕНИЯ КЛАССОВ -------------
// ====================================================================
class AgentMLP;                 // ИСПРАВЛЕНО: Утвержденное имя класса сети для Радара v1.0
class WeightSerializer;
class DeepMetaDirectorAI;       // ИИ-Архитектор (Анализ важности + Backprop)
class MultiProfileDataGenerator; // Симулятор 4-х полярных теннисных сред
class ModelLoader;              // Динамический конфигурируемый загрузчик моделей

    // Прототип нашей главной изолированной функции инкубатора ИИ
void main1();

// ====================================================================
// --- МОДУЛЬ base1: РЕАЛИЗАЦИЯ МАТЕМАТИЧЕСКИХ ФУНКЦИЙ АКТИВАЦИИ -------
// ====================================================================
// Функция активации Сигмоида для мягкого сжатия сигналов на выходе
double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Производная Сигмоиды, принимающая уже активированный выход f(x) для Backpropagation
double sigmoid_derivative(double x) {
    return x * (1.0 - x);
}

// Активация LeakyReLU для скрытого слоя (Защита от эффекта отмирания нейронов)
double leaky_relu(double x) {
    return (x > 0) ? x : 0.01 * x;
}

// Производная LeakyReLU для расчета дельт скрытого слоя
double leaky_relu_derivative(double x) {
    return (x > 0) ? 1.0 : 0.01;
}
// ====================================================================
// --- ВСПЛЫВАЮЩАЯ СТРУКТУРА МАТРИЦЫ СИНАПСОВ (РЕАЛИЗАЦИЯ) ------------
// ====================================================================
struct Matrix {
    std::vector<std::vector<double>> W; // Строки = выходные нейроны, Столбцы = входы
    std::vector<double> b;              // Вектор смещений (biases)

    Matrix(int input_size, int output_size) {
        W.assign(output_size, std::vector<double>(input_size, 0.0));
        b.assign(output_size, 0.0);
    }
};

//=================================
int main() {

    main1();
    return 0;
}
// ====================================================================
// --- 1. КЛАСС СЕТИ AGENT_MLP (ПОЛНОЕ ОПИСАНИЕ СТРУКТУРЫ) -------------
// ====================================================================
class AgentMLP {
public:
    int id;
    Matrix W1, W2;
    std::vector<double> Z1; // Буфер скрытого слоя (Поведение сети)
    std::vector<double> last_hidden_sums; // Суммы до активации LeakyReLU
    double last_output_sum;               // Сумма на выходе до Сигмоиды

    AgentMLP(int agent_id) : W1(INPUT_SIZE, HIDDEN_SIZE), W2(HIDDEN_SIZE, 1), last_output_sum(0.0) {
        id = agent_id;
        last_hidden_sums.resize(HIDDEN_SIZE, 0.0);
        Z1.resize(HIDDEN_SIZE, 0.0);

        // Инициализация Ксавье для работы в нормализованном поле
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            for (int j = 0; j < INPUT_SIZE; ++j) {
                W1.W[i][j] = (((std::rand() % 100) / 100.0) * 2.0 - 1.0) * std::sqrt(2.0 / INPUT_SIZE);
            }
            W2.W[i][0] = (((std::rand() % 100) / 100.0) * 2.0 - 1.0) * std::sqrt(2.0 / HIDDEN_SIZE);
        }
    }

    double forward(const std::vector<double>& input) {
        // Просчет скрытого слоя Z1
        for (size_t i = 0; i < W1.W.size(); ++i) {
            double sum = W1.b[i];
            for (size_t j = 0; j < input.size(); ++j) { sum += input[j] * W1.W[i][j]; }
            last_hidden_sums[i] = sum;
            Z1[i] = leaky_relu(sum);
        }
        // Просчет выходного нейрона (W2)
        double output_sum = W2.b[0];
        for (size_t j = 0; j < Z1.size(); ++j) { output_sum += Z1[j] * W2.W[j][0]; }
        last_output_sum = output_sum;
        return sigmoid(output_sum);
    }

    double predict(const std::vector<double>& input) {
        return 12.0 + forward(input) * 27.0;
    }
};



// ====================================================================
// --- 2. КЛАСС ИИ-АРХИТЕКТОР (ПОЛНОЕ ОПИСАНИЕ СТРУКТУРЫ) --------------
// ====================================================================
// ====================================================================
// --- КЛАСС ИИ-АРХИТЕКТОР (УНИЧТОЖЕНИЕ ОШИБОК СВЯЗКИ ТИПОВ E0349) ----
// ====================================================================
class DeepMetaDirectorAI {
private:
    double delta_h = 0.00001;     // Шаг приращения веса для вычисления численного градиента
    double learning_rate = 0.05;  // Скорость градиентного спуска
    double max_grad_norm = 5.0;   // Порог Gradient Clipping (Защита от взрыва весов)

    // Функция жесткого ограничения пиков градиентов
    double clipGradient(double grad) {
        return std::clamp(grad, -max_grad_norm, max_grad_norm);
    }

    // Вспомогательный расчет среднеквадратичной ошибки (MSE) на пакете данных
    double calculateBatchError(AgentMLP& agent, const std::vector<std::vector<double>>& batch, const std::vector<double>& targets) {
        double total_error = 0.0;
        for (size_t i = 0; i < batch.size(); ++i) {
            double pred = agent.forward(batch[i]); // Сверяем внутренний коэффициент
            total_error += std::pow(pred - targets[i], 2);
        }
        return total_error / batch.size();
    }

public:
    std::vector<double> feature_importance_scores; // Накопленные индексы важности признаков

    DeepMetaDirectorAI() {
        feature_importance_scores.assign(INPUT_SIZE, 0.0);
    }

    // ЭТАП 1: Классический алгоритм обратного распространения ошибки (Глубокая прошивка связей)
    void runBackpropagation(AgentMLP& agent, const std::vector<double>& features, double target_normalized) {
        double predicted_coeff = agent.forward(features);
        double loss_gradient = 2.0 * (predicted_coeff - target_normalized);
        double output_delta = loss_gradient * sigmoid_derivative(predicted_coeff);

        // Вычисляем дельты ошибок для скрытого слоя Z1
        std::vector<double> hidden_deltas(HIDDEN_SIZE, 0.0);
        for (int h = 0; h < HIDDEN_SIZE; ++h) {
            // ИСПРАВЛЕНИЕ СТРОКИ 171: W2.W имеет размерность [1 нейрон][8 входов]. Обращаемся по индексам [0][h]
            hidden_deltas[h] = output_delta * agent.W2.W[0][h] * leaky_relu_derivative(agent.last_hidden_sums[h]);
        }

        // Коррекция синапсов слоя Скрытый -> Выход (W2)
        for (int h = 0; h < HIDDEN_SIZE; ++h) {
            // ИСПРАВЛЕНИЕ СТРОКИ 177: обращение по строгим индексам [0][h] к двумерной структуре Matrix W2
            agent.W2.W[0][h] -= learning_rate * output_delta * agent.Z1[h];
        }
        // ИСПРАВЛЕНИЕ СТРОКИ 179: Выходной bias — это единственный элемент вектора W2.b по индексу 0
        agent.W2.b[0] -= learning_rate * output_delta;

        // Коррекция синапсов слоя Вход -> Скрытый (W1)
        for (int h = 0; h < HIDDEN_SIZE; ++h) {
            for (int in = 0; in < INPUT_SIZE; ++in) {
                agent.W1.W[h][in] -= learning_rate * hidden_deltas[h] * features[in];
            }
            agent.W1.b[h] -= learning_rate * hidden_deltas[h];
        }
    }

    // ЭТАП 2: Численный мета-анализ для составления глобальной карты важности факторов
    void runMetaAnalysis(AgentMLP& agent, const std::vector<std::vector<double>>& match_batch, const std::vector<double>& targets) {
        double base_error = calculateBatchError(agent, match_batch, targets);

        for (int in = 0; in < INPUT_SIZE; ++in) {
            double feature_impact_accumulator = 0.0;
            for (int h = 0; h < HIDDEN_SIZE; ++h) {
                double original_w = agent.W1.W[h][in];
                agent.W1.W[h][in] = original_w + delta_h;

                double error_plus = calculateBatchError(agent, match_batch, targets);
                double weight_impact = clipGradient((error_plus - base_error) / delta_h);
                feature_impact_accumulator += std::abs(weight_impact);

                agent.W1.W[h][in] = original_w;
            }
            feature_importance_scores[in] += feature_impact_accumulator / HIDDEN_SIZE;
        }
    }

    void printMetaAnalysisReport() {
        double total_importance = std::accumulate(feature_importance_scores.begin(), feature_importance_scores.end(), 0.0);
        if (total_importance == 0) total_importance = 1.0;
        std::cout << "\n====================================================================\n";
        std::cout << " 📈 CONTEXT REPORT: FEATURE IMPORTANCE STATE (PM-RADAR V1.0)\n";
        std::cout << "====================================================================\n";
        for (int i = 0; i < INPUT_SIZE; ++i) {
            double percentage = (feature_importance_scores[i] / total_importance) * 100.0;
            std::cout << std::left << std::setw(22) << FEATURE_NAMES[i] << std::fixed << std::setprecision(1) << percentage << "%\n";
        }
        std::cout << "====================================================================\n";
    }
};
// ====================================================================
// --- 3. КЛАСС MODEL_LOADER (ИСПРАВЛЕНО СЧИТЫВАНИЕ double ПО ИНДЕКСУ) -
// ====================================================================
class ModelLoader {
private:
    std::string weights_filepath;
    std::string architect_filepath;

public:
    ModelLoader() : weights_filepath(""), architect_filepath("") {}

    void configurePaths(const std::string& agent_path, const std::string& arch_path) {
        weights_filepath = agent_path;
        architect_filepath = arch_path;
    }

    void freezeSystem(const AgentMLP& agent, const DeepMetaDirectorAI& architect) const {
        if (weights_filepath.empty() || architect_filepath.empty()) return;

        std::ofstream a_file(weights_filepath);
        if (a_file.is_open()) {
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                for (int j = 0; j < INPUT_SIZE; ++j) { a_file << agent.W1.W[i][j] << " "; }
                a_file << "\n";
            }
            for (int j = 0; j < HIDDEN_SIZE; ++j) { a_file << agent.W2.W[0][j] << " "; }
            // ИСПРАВЛЕНИЕ: Выводим элемент double по индексу, убирая ошибку E0349!
            a_file << "\n" << agent.W2.b[0] << "\n";
            for (int i = 0; i < HIDDEN_SIZE; ++i) { a_file << agent.W1.b[i] << " "; }
            a_file.close();
        }

        std::ofstream arch_file(architect_filepath);
        if (arch_file.is_open()) {
            for (int i = 0; i < INPUT_SIZE; ++i) { arch_file << architect.feature_importance_scores[i] << " "; }
            arch_file.close();
        }
        std::cout << "[+] ModelLoader: Локальные слепки системы успешно зафиксированы на диск.\n";
    }

    bool thawSystem(AgentMLP& agent, DeepMetaDirectorAI& architect) const {
        if (weights_filepath.empty() || architect_filepath.empty()) return false;

        std::ifstream a_file(weights_filepath);
        std::ifstream arch_file(architect_filepath);
        if (!a_file.is_open() || !arch_file.is_open()) return false;

        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            for (int j = 0; j < INPUT_SIZE; ++j) { a_file >> agent.W1.W[i][j]; }
        }
        for (int j = 0; j < HIDDEN_SIZE; ++j) { a_file >> agent.W2.W[0][j]; }
        a_file >> agent.W2.b[0]; // ИСПРАВЛЕНИЕ: Считываем строго в double по индексу
        for (int i = 0; i < HIDDEN_SIZE; ++i) { a_file >> agent.W1.b[i]; }
        a_file.close();

        for (int i = 0; i < INPUT_SIZE; ++i) { arch_file >> architect.feature_importance_scores[i]; }
        arch_file.close();
        return true;
    }
};
// ====================================================================
// --- КЛАСС WEIGHT_SERIALIZER (РЕАЛИЗАЦИЯ С ФИКСАЦИЕЙ ОШИБОК ПОТОКА) --
// ====================================================================
class WeightSerializer {
public:
    // Сохранение весов и смещений (biases) в файл конфигурации
    static void saveWeights(const AgentMLP& agent, const std::string& filepath) {
        std::ofstream file(filepath);
        if (!file.is_open()) return;

        // 1. Запись матрицы весов Вход -> Скрытый слой (W1)
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            for (int j = 0; j < INPUT_SIZE; ++j) {
                file << agent.W1.W[i][j] << " ";
            }
            file << "\n";
        }

        // 2. Запись вектора весов Скрытый -> Выход (W2)
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            file << agent.W2.W[0][j] << " ";
        }
        file << "\n";

        // 3. Запись смещений скрытого слоя (biases W1)
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            file << agent.W1.b[i] << " ";
        }

        // 4. Запись смещения выходного слоя (bias W2.b[0]) - ИСПРАВЛЕНИЕ ОШИБКИ E0349
        file << "\n" << agent.W2.b[0] << "\n";

        file.close();
        std::cout << "[+] WeightSerializer: Синапсы зафиксированы и сохранены в '" << filepath << "'.\n";
    }

    // Загрузка весов и смещений (biases) из файла конфигурации
    static bool loadWeights(AgentMLP& agent, const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) return false;

        // 1. Чтение матрицы весов Вход -> Скрытый слой (W1)
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            for (int j = 0; j < INPUT_SIZE; ++j) {
                file >> agent.W1.W[i][j];
            }
        }

        // 2. Чтение вектора весов Скрытый -> Выход (W2)
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            file >> agent.W2.W[0][j];
        }

        // 3. Чтение смещений скрытого слоя (biases W1)
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            file >> agent.W1.b[i];
        }

        // 4. Чтение смещения выходного слоя (bias W2.b[0]) - ИСПРАВЛЕНИЕ ОШИБКИ E0349
        file >> agent.W2.b[0];

        file.close();
        std::cout << "[+] WeightSerializer: Конфигурация весов успешно импортирована из '" << filepath << "'.\n";
        return true;
    }
};

// ====================================================================
// --- КЛАСС ГЕНЕРАТОРА ТЕННИСНЫХ МИКРОСРЕД (ЧЕСТНАЯ РЕАЛИЗАЦИЯ) ------
// ====================================================================
// ====================================================================
// --- КЛАСС ГЕНЕРАТОРА ТЕННИСНЫХ МИКРОСРЕД (ПРАВИЛЬНЫЙ СИНТАКСИС) ----
// ====================================================================
class MultiProfileDataGenerator {
public:
    // Метод генерации матча (теперь без ошибочного MultiProfileDataGenerator:: перед именем)
    std::pair<std::vector<double>, double> generateMatch() {
        std::vector<double> raw_features(INPUT_SIZE);
        double target_total = 22.0;

        // Выбираем 1 из 4 обособленных теннисных сценариев (0, 1, 2, 3)
        int court_sub_type = std::rand() % 4;

        // Базовые силы подач игроков (от 0.60 до 0.95)
        double p1_s = 0.60 + (std::rand() % 36) / 100.0;
        double p2_s = 0.60 + (std::rand() % 36) / 100.0;

        // БАЛАНСИРОВКА: В половине случаев для медленного грунта создаем разгром (Skill Gap)
        if (court_sub_type == 3 && (std::rand() % 2 == 0)) {
            p1_s = 0.95; // Сверхсильный фаворит
            p2_s = 0.60; // Аутсайдер
        }

        // НАПОЛНЕНИЕ ПАРАМЕТРОВ КОРТА (Явно заполняем ячейки 0, 1, 2)
        if (court_sub_type == 0) {
            // 🚀 1. БЫСТРЫЙ ХАРД
            raw_features[0] = 0.0;   // Court Surface (0 - Хард)
            raw_features[1] = 100.0; // Court Altitude (Уровень моря)
            raw_features[2] = 0.79 + (std::rand() % 11) / 100.0; // Court Hold % (Высокий)
            target_total = 20.0 + (p1_s * 6.0) + (p2_s * 6.0);
        }
        else if (court_sub_type == 1) {
            // 🧱 2. МЕДЛЕННЫЙ ХАРД (Индиан-Уэллс)
            raw_features[0] = 0.25;  // Шершавый хард
            raw_features[1] = 400.0; // Высота пустыни
            raw_features[2] = 0.71 + (std::rand() % 8) / 100.0;  // Сниженное удержание подачи
            target_total = 24.0 + (p1_s * 4.0) + (p2_s * 4.0);
        }
        else if (court_sub_type == 2) {
            // 🔥 3. БЫСТРЫЙ ГРУНТ (Мадрид)
            raw_features[0] = 0.75;  // Маркер быстрого грунта
            raw_features[1] = 680.0; // Высокогорье
            raw_features[2] = 0.75 + (std::rand() % 9) / 100.0;  // Повышенный холд для грунта
            target_total = 18.0 + (0.75 * 12.0) + (p1_s * 3.0) + (p2_s * 3.0);
        }
        else {
            // 🐊 4. МЕДЛЕННЫЙ ГРУНТ (Рим - Болото)
            raw_features[0] = 1.0;   // Классический грунт
            raw_features[1] = 10.0;  // Уровень моря
            raw_features[2] = 0.63 + (std::rand() % 11) / 100.0; // Низкое удержание подачи

            // Математическое ожидание разгрома при высоком Skill Gap
            double skill_gap = std::abs(p1_s - p2_s);
            target_total = 29.0 - (skill_gap * 35.0) + (raw_features[0] * 5.0);
        }

        // НАПОЛНЕНИЕ ПАРАМЕТРОВ ИГРОКА 1 (Явно заполняем ячейки 3, 4, 5)
        raw_features[3] = p1_s;
        raw_features[4] = static_cast<double>(std::rand() % 2); // P1 Chaos Index (0 или 1)
        raw_features[5] = static_cast<double>(std::rand() % 2); // P1 Plot Style (0 или 1)

        // НАПОЛНЕНИЕ ПАРАМЕТРОВ ИГРОКА 2 (Явно заполняем ячейки 6, 7, 8)
        raw_features[6] = p2_s;
        raw_features[7] = static_cast<double>(std::rand() % 2); // P2 Chaos Index
        raw_features[8] = static_cast<double>(std::rand() % 2); // P2 Plot Style

        // Влияние драматургии на длину матча
        if (raw_features[5] == 1.0) target_total += 1.5;
        if (raw_features[8] == 1.0) target_total += 1.5;

        // ЖЕСТКАЯ Z-SCORE НОРМАЛИЗАЦИЯ (СТРОГО ОДИН В ОДИН ПО ИНДЕКСАМ)
        std::vector<double> normalized(INPUT_SIZE);
        normalized[0] = (raw_features[0] - 0.5) / 0.5;
        normalized[1] = (raw_features[1] - 500.0) / 500.0;
        normalized[2] = (raw_features[2] - 0.775) / 0.125;

        normalized[3] = (raw_features[3] - 0.775) / 0.175;
        normalized[4] = (raw_features[4] == 1.0) ? 1.0 : -1.0;
        normalized[5] = (raw_features[5] == 1.0) ? 1.0 : -1.0;

        normalized[6] = (raw_features[6] - 0.775) / 0.175;
        normalized[7] = (raw_features[7] == 1.0) ? 1.0 : -1.0;
        normalized[8] = (raw_features[8] == 1.0) ? 1.0 : -1.0;

        return { normalized, std::clamp(target_total, 12.0, 39.0) };
    }
};


// ====================================================================
// --- МОДУЛЬ base1: ИЗОЛИРОВАННАЯ ФУНКЦИЯ ИНКУБАТОРА (MAIN1) ---------
// ====================================================================
void main1() {
    // Инициализация системного генератора случайных чисел для инкубатора ИИ
    std::srand(static_cast<unsigned int>(std::time(nullptr)));

    const std::string weight_file = "weights_data.txt";
    const std::string architect_file = "architect_data.txt";

    MultiProfileDataGenerator data_gen; // Сбалансированный генератор полярных сред
    DeepMetaDirectorAI meta_director;   // ИИ-Архитектор (Анализ важности + Backprop)
    AgentMLP agent(1);                  // ИСПРАВЛЕНО: Каноничное имя класса нейросети

    // Инициализируем новый загрузчик моделей и жестко привязываем к нему пути
    ModelLoader loader;
    loader.configurePaths(weight_file, architect_file);

    // ИСПРАВЛЕНО: Проверяем наличие конфигурации на диске через новый ModelLoader без аргументов файлов
    bool weights_exist = loader.thawSystem(agent, meta_director);
    bool architect_exist = weights_exist; // Автоматически валидируется сквозным методом thawSystem

    // --- ДВУХЭТАПНЫЙ ЦИКЛ ОБУЧЕНИЯ (Включается только если файлы не найдены на диске) ---
    if (!weights_exist) {
        const int BATCH_SIZE = 100;
        const int TRAINING_STEPS = 1800; // 1800 шагов комбинированного обучения

        std::cout << "====================================================================\n";
        std::cout << " SYSTEM LOG: TRAINING VIA TWO-STAGE META & BACKPROPAGATION CORES\n";
        std::cout << "====================================================================\n";
        std::cout << "Target configurations not found. Launching training process...\n";

        for (int step = 0; step < TRAINING_STEPS; ++step) {
            std::vector<std::vector<double>> batch_features;
            std::vector<double> batch_targets_normalized;

            for (int b = 0; b < BATCH_SIZE; ++b) {
                auto [features, actual_total] = data_gen.generateMatch();
                batch_features.push_back(features);

                // Нормализуем таргет (истинный тотал геймов) в строгий диапазон [0, 1]
                double normalized_target = (actual_total - 12.0) / 27.0;
                batch_targets_normalized.push_back(normalized_target);

                // ШАГ 1: Ювелирный градиентный спуск Backpropagation для каждого примера в батче
                meta_director.runBackpropagation(agent, features, normalized_target);
            }

            // ШАГ 2: Параллельный численный мета-анализ для трекинга глобальной важности
            meta_director.runMetaAnalysis(agent, batch_features, batch_targets_normalized);
        }
        std::cout << "Training successfully completed.\n";

        // ИСПРАВЛЕНИЕ: Фиксируем всю систему одной автономной командой без хардкода имен файлов
        loader.freezeSystem(agent, meta_director);
    }
    else {
        std::cout << "====================================================================\n";
        std::cout << " SYSTEM LOG: REPPING PRE-TRAINED DEEP NET CONFIGURATIONS\n";
        std::cout << "====================================================================\n";
        std::cout << "[+] All cores are frozen and locked. Bypassing incubator training loops.\n";
    }

    // Выводим фундаментальный аналитический отчет прематч-радара
    meta_director.printMetaAnalysisReport();

    // --- СТРЕСС-ТЕСТ НА ДАННЫХ ВНЕ ОБУЧЕНИЯ (OUT-OF-DISTRIBUTION EXAM) ---
    std::cout << "\n🎯 EXAM: ACCURACY CHECK AFTER DEEP BACKPROPAGATION:\n";
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(30) << "Match Context Description"
        << std::setw(15) << "Actual Total"
        << std::setw(18) << "Model Prediction"
        << "Absolute Error\n";
    std::cout << "--------------------------------------------------------------------\n";

    // Экзамен 1: Быстрый Высокогорный Грунт (Мадрид)
    std::vector<double> unseen_madrid_clay = { 0.5, 0.36, 0.36, 0.5, -1.0, -1.0, 0.4, -1.0, -1.0 };
    double actual_1 = 32.5;
    double pred_1 = agent.predict(unseen_madrid_clay);
    std::cout << std::left << std::setw(30) << "1. Madrid Fast Clay"
        << std::setw(15) << actual_1
        << std::setw(18) << std::fixed << std::setprecision(2) << pred_1
        << std::setprecision(2) << std::abs(pred_1 - actual_1) << "\n";

    // Экзамен 2: Медленный вязкий грунт Рима (РАЗГРОМ: Огромный Дисбаланс Сил)
    std::vector<double> unseen_rome_clay = { 1.0, -0.98, -1.08, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0 };
    double actual_2 = 16.0;
    double pred_2 = agent.predict(unseen_rome_clay);
    std::cout << std::left << std::setw(30) << "2. Rome Ultra-Slow Clay"
        << std::setw(15) << actual_2
        << std::setw(18) << std::fixed << std::setprecision(2) << pred_2
        << std::setprecision(2) << std::abs(pred_2 - actual_2) << "\n";

    // Экзамен 3: Медленный хард Индиан-Уэллса
    std::vector<double> unseen_slow_hard = { -0.5, -0.2, -0.52, 0.3, 1.0, 1.0, 0.2, 1.0, 1.0 };
    double actual_3 = 29.5;
    double pred_3 = agent.predict(unseen_slow_hard);
    std::cout << std::left << std::setw(30) << "3. Indian Wells Slow Hard"
        << std::setw(15) << actual_3
        << std::setw(18) << std::fixed << std::setprecision(2) << pred_3
        << std::setprecision(2) << std::abs(pred_3 - actual_3) << "\n";

    std::cout << "====================================================================\n";
}
