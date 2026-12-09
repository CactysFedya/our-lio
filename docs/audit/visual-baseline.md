# LIO-D4a: визуальная базовая линия

Экспорт существующего moving-platform A/B benchmark без изменения алгоритма. Сравнение V3.2 и stability-aware OUR-LIO, не Schmidt и не FAST-LIVO2. 6 warm-up + 12 dynamic сканов, начальная поза плюс 18 оценок, 19 строк каждой траектории, timestamp в секундах, xyz в метрах, quaternion xyzw. Точки карты — центры валидных surfel, не сырые зарегистрированные точки. Эталонные статические точки и начальный динамический объект экспортируются отдельно, не считать начальный объект эталоном конечной карты.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOUR_LIO_BUILD_ROS2=OFF
cmake --build build --parallel 2 --target dynamic_motion_ab_benchmark
./build/dynamic_motion_ab_benchmark --export results/visual
```

Выберите новый каталог для каждого запуска. Файлы truth.tum, baseline.tum, stability.tum; baseline-map.ply, stability-map.ply, truth-static.ply, truth-initial-dynamic.ply; errors.csv (полная ошибка положения и signed Z, включая начальное состояние и прогрев). CI сравнивает stdout с обычным запуском, проверяет структуру, конечность, timestamps, quaternion norm и согласие RMS без warm-up. Поддержка конкретного импорта TUM в стороннем viewer не проверена; PLY можно открывать отдельно. Квалификация на Mac для нового экспорта ещё не проведена. D4b — реализация новой модели регистрации, не входит в этот PR.
