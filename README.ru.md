# Our-LIO

**Исследовательский прототип LiDAR–инерциальной одометрии с tightly coupled ESKF, voxel/surfel-картой, защитой от вырожденной геометрии и stability-aware обновлением карты.**

[English](README.md) · [Русский](README.ru.md)

`C++20` · `Eigen` · `LiDAR` · `IMU` · `ESKF` · `Point-to-plane` · `Surfel map` · `ROS 2 (опционально)`

> Статус: активный исследовательский/инженерный прототип. Our-LIO — это проект одометрии и построения устойчивой локальной карты, а не законченный production SLAM.

## Зачем создан проект

Our-LIO — самостоятельная разработка LiDAR–инерциального оценивателя. Проект начинался с геометрической point-to-plane регистрации, после чего в него последовательно добавлялись IMU propagation, deskew LiDAR-скана, error-state Kalman filter, tightly coupled LiDAR updates, анализ наблюдаемости и вырожденности, временная устойчивость геометрии и защита постоянной карты.

Основная идея разработки — сохранить алгоритм понятным и управляемым экспериментально: ключевые компоненты проверяются отдельными тестами, последовательными интеграционными тестами и абляциями.

## Pipeline

```text
LiDAR points                         IMU measurements
     |                                      |
     |                                      v
     |                              IMU propagation
     |                                      |
     +-------------> scan deskew <----------+
                         |
                         v
                  predicted state
                         |
                         v
               voxel / surfel map
                         |
                         v
             point-to-plane association
                         |
                         v
             tightly coupled ESKF update
                         |
              +----------+-----------+
              |                      |
              v                      v
           odometry          observability / stability
                                     |
                                     v
                         stability-aware map fusion
                                     |
                                     v
                              persistent map
```

## Что реализовано

### LiDAR и движение

- point-to-plane registration;
- pose history и интерполяция;
- deskew LiDAR-скана;
- voxel/surfel map и ассоциация геометрии.

### Инерциальное оценивание

- детерминированный IMU propagation;
- тесты интегрирования вращения и ускорения;
- error-state filter;
- ESKF LiDAR–inertial odometry;
- point-to-plane ESKF measurement update;
- tightly coupled LIO для последовательностей сканов.

### Устойчивость оценивания и карты

- анализ геометрической наблюдаемости;
- тесты corridor / degenerate geometry;
- degeneracy protection;
- temporal surfel stability;
- stability-aware measurements и map updates;
- защита persistent map;
- candidate geometry / candidate voxel;
- защита накопленной карты от кратковременного ошибочного innovation.

### Интеграция и эксперименты

- ROS 2 input probe;
- ROS 2 LIO runner;
- odometry → TF bridge;
- визуализация карты и stability;
- синтетические regression-тесты;
- инструменты для real-data benchmark;
- component/map-fusion ablation benchmarks;
- offline-анализ persistent geometry и покрытия карты.

При этом `our_lio_core` специально остаётся независимым от ROS 2. ROS 2 подключается отдельным опциональным слоем.

## Структура

```text
include/our_lio/       публичные C++ интерфейсы
src/
  estimation/          LIO, ESKF, measurement updates
  imu/                 IMU propagation
  lidar/               deskew
  map/                 voxel/surfel map, candidate geometry
  motion/              pose history
  registration/        геометрическая регистрация
  stability/           temporal stability и persistence

tests/                 unit, sequence, integration и ablation tests
tools/analysis/         offline-анализ карты и benchmark
tools/ros2/             опциональная ROS 2 интеграция
```

## Сборка

### Core

Требования:

- CMake >= 3.20
- компилятор с C++20
- Eigen3

```bash
git clone https://github.com/CactysFedya/our-lio.git
cd our-lio

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### ROS 2

Для core ROS 2 не требуется. Для интеграционных инструментов нужен ROS 2 environment с `ament_cmake`, `rclcpp`, `sensor_msgs`, `nav_msgs`, `geometry_msgs` и `tf2_ros`.

```bash
cmake -S . -B build-ros2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DOUR_LIO_BUILD_ROS2=ON

cmake --build build-ros2 -j
```

## Тесты

В проекте есть отдельные проверки для:

- регистрации;
- IMU propagation / rotation / acceleration;
- pose history и deskew;
- LIO integration и sequence odometry;
- error-state filter;
- ESKF LIO;
- point-to-plane ESKF update;
- tightly coupled LIO;
- geometry observability и uncertainty;
- degeneracy protection;
- temporal stability;
- stability-aware measurement и map fusion;
- persistent-map behavior;
- candidate/new-static-geometry handling;
- map snapshot и интеграционных сценариев.

Кроме обычных тестов сохранены A/B и ablation benchmark executables: проект развивается как экспериментальная система, а не только как финальная black-box реализация.

## Принципы архитектуры

1. **Core отдельно от middleware.** ROS 2 — адаптер, а не обязательная зависимость алгоритма.
2. **Tightly coupled estimation.** LiDAR residuals используются непосредственно в error-state estimator.
3. **Observability — часть оценивателя.** Слабая геометрия и corridor degeneracy рассматриваются явно.
4. **Безопасное обновление карты.** Новая/неустойчивая геометрия не должна сразу получать тот же вес, что уже подтверждённая структура.
5. **Проверяемые этапы.** Крупные механизмы тестируются отдельно до полной интеграции.

## Текущее направление

Основной фокус — локальная LiDAR–инерциальная одометрия и построение устойчивой карты. Дальнейшие естественные направления: более длинные реальные прогоны, улучшение calibration/noise model, глобальные ограничения, GNSS/RTK, loop/global optimization при необходимости и профилирование для embedded deployment.

## Чего здесь пока нет

Our-LIO пока не позиционируется как полный SLAM. В частности, loop closure, global pose graph, GNSS/RTK fusion и long-term multi-session mapping не заявлены как законченные возможности.

Это сознательная граница проекта: репозиторий сосредоточен на estimator, локальной геометрии, устойчивости и поведении persistent map.

## Версия

В `CMakeLists.txt` текущая версия проекта — `0.1.0`.

## Лицензия

Публичная лицензия для репозитория пока не выбрана. Пока файл лицензии не добавлен, стандартные права open-source redistribution автоматически не предоставляются.
