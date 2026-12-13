import random
import time
import sys
import csv
from multiprocessing import Process, Value, Lock, Array, cpu_count

# ================= НАСТРОЙКИ =================
MODE = "run"        # "run" = один запуск (уровень "3");  "bench" = замеры для отчёта
VERIFY = True       # сверить многопроцессный результат с однопоточным эталоном
SIZES = [300, 500, 700]   # размеры квадратных матриц для режима "bench"
REPEATS = 3         # повторов на каждую комбинацию (методичка советует 5 — увеличь, если есть время)
# =============================================

def generate_matrices(n, m, k):
    """Случайные числа 0..9. Время генерации НЕ входит в замер."""
    A = [[random.randint(0, 9) for _ in range(m)] for _ in range(n)]
    B = [[random.randint(0, 9) for _ in range(k)] for _ in range(m)]
    return A, B

def _to_flat(matrix, rows, cols):
    """Список списков -> одномерный массив в РАЗДЕЛЯЕМОЙ памяти (64-бит)."""
    flat = Array('q', rows * cols, lock=False)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            flat[idx] = matrix[r][c]
            idx += 1
    return flat

def _worker(r0, r1, n, m, k, A_flat, B_flat, C_flat, counter, counter_lock):
    """Считает строки [r0, r1) матрицы результата. Работает в отдельном процессе."""
    for i in range(r0, r1):
        row_a = i * m          # смещение начала i-й строки A в одномерном массиве
        for j in range(k):
            s = 0
            for t in range(m):
                s += A_flat[row_a + t] * B_flat[t * k + j]
            C_flat[i * k + j] = s
        # после каждой готовой строки обновляем ОБЩИЙ счётчик.
        # Блокировка обязательна: несколько процессов пишут в одну переменную (гонка данных).
        with counter_lock:
            counter.value += 1

def multiply_parallel(A, B, T, show_progress=True):
    n, m, k = len(A), len(B), len(B[0])
    # Копируем A и B в разделяемую память ОДИН раз — процессы только читают (lock не нужен)
    A_flat = _to_flat(A, n, m)
    B_flat = _to_flat(B, m, k)
    C_flat = Array('q', n * k, lock=False)   # каждый процесс пишет в СВОИ строки -> lock не нужен
    counter = Value('i', 0)
    counter_lock = Lock()

    procs = []
    start = time.perf_counter()              # монотонный таймер высокого разрешения
    for p in range(T):
        r0 = (p * n) // T
        r1 = ((p + 1) * n) // T
        if r0 >= r1:
            continue                         # этому процессу строк не досталось (случай T > n)
        pr = Process(target=_worker,
                     args=(r0, r1, n, m, k, A_flat, B_flat, C_flat, counter, counter_lock))
        procs.append(pr)
        pr.start()

    if show_progress:
        while any(p.is_alive() for p in procs):
            with counter_lock:
                done = counter.value
            print(f"\rПрогресс: {int(done / n * 100)}%", end="", flush=True)
            time.sleep(0.1)
        print("\rПрогресс: 100%")

    for p in procs:
        p.join()                             # главный процесс ждёт всех рабочих
    elapsed = time.perf_counter() - start
    return elapsed, sum(C_flat), C_flat

def multiply_sequential_checksum(A, B):
    """Одиночный эталон для проверки корректности."""
    n, m, k = len(A), len(B), len(B[0])
    total = 0
    for i in range(n):
        for j in range(k):
            s = 0
            for t in range(m):
                s += A[i][t] * B[t][j]
            total += s
    return total

def run_single():
    if len(sys.argv) > 4:
        n, m, k, T = (int(sys.argv[i]) for i in range(1, 5))
    else:
        n = m = k = 400; T = 4
        print("Аргументы не заданы -> по умолчанию 400 400 400 4")
    print(f"Генерация A({n}x{m}) и B({m}x{k})...")
    A, B = generate_matrices(n, m, k)
    print(f"Умножение в {T} процессах...")
    t, chk, _ = multiply_parallel(A, B, T, show_progress=True)
    print(f"Время: {t:.4f} с | Контрольная сумма: {chk}")
    if VERIFY and n <= 300:
        print("Проверка по однопоточному эталону...")
        ref = multiply_sequential_checksum(A, B)
        print("OK, результат совпадает" if ref == chk else f"ОШИБКА: эталон {ref} != {chk}")

def run_benchmark():
    logical = cpu_count()
    Ts = list(range(1, logical + 1)) + [int(1.5 * logical), 2 * logical, 4 * logical]
    Ts = sorted(set(Ts))
    results = {}
    for size in SIZES:
        print(f"\n=== Размер {size}x{size}x{size} ===")
        A, B = generate_matrices(size, size, size)
        _ = multiply_parallel(A, B, 2, show_progress=False)   # прогрев
        for T in Ts:
            times = []
            for _ in range(REPEATS):
                t, _c, _f = multiply_parallel(A, B, T, show_progress=False)
                times.append(t)
            times.sort()
            trimmed = times[1:-1] if len(times) > 2 else times   # отбросить min и max
            avg = sum(trimmed) / len(trimmed)
            results.setdefault(size, {})[T] = avg
            print(f"T={T:3d}  время={avg:.3f}s")
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["size", "T", "avg_time", "speedup", "efficiency"])
        for size in SIZES:
            t1 = results[size][1]
            for T in Ts:
                avg = results[size][T]
                w.writerow([size, T, round(avg, 4), round(t1 / avg, 3), round((t1 / avg) / T, 3)])
    print("\nГотово -> results.csv лежит в папке со скриптом (открой в Excel для графиков).")

if __name__ == "__main__":
    if MODE == "bench":
        run_benchmark()
    else:
        run_single()