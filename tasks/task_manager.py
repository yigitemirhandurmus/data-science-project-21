import numpy as np
from scipy import stats


# Açıklama: Verilen büyü başarı sonuçlarının (1=başarılı, 0=başarısız)
# ortalama başarı oranını döndürür.
# Input: spell_results: List[int]
# Output: float (0 ile 1 arasında)
# Örnek:
# calculate_mean_success_rate([1, 0, 1, 1]) → 0.75
def calculate_mean_success_rate(spell_results):
    if len(spell_results) == 0:
        return 0.0
    return float(np.mean(spell_results))


# Açıklama: İki büyü grubunun başarı oranlarının farkını Z-Test ile karşılaştırır.
# Input: sample1: List[int], sample2: List[int]
# Output: (z_stat: float, p_value: float)
# Örnek:
# perform_z_test([1,0,1,1], [0,1,0,0]) → (z_stat=1.41, p_value=0.15)
def perform_z_test(sample1, sample2):
    n1 = len(sample1)
    n2 = len(sample2)
    if n1 == 0 or n2 == 0:
        raise ValueError("Örneklem grupları boş olamaz.")

    x1 = sum(sample1)
    x2 = sum(sample2)
    p1 = x1 / n1
    p2 = x2 / n2

    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))

    if se == 0:
        return 0.0, 1.0

    z_stat = (p1 - p2) / se
    p_value = 2 * stats.norm.sf(abs(z_stat))

    return float(z_stat), float(p_value)


# Açıklama: İki grubun başarı oranları arasındaki farkı T-Test ile karşılaştırır.
# Input: sample1: List[int], sample2: List[int]
# Output: (t_stat: float, p_value: float)
# Örnek:
# perform_t_test([3,4,5], [2,3,2]) → (1.5, 0.18)
def perform_t_test(sample1, sample2):
    arr1 = np.asarray(sample1, dtype=float)
    arr2 = np.asarray(sample2, dtype=float)

    if len(arr1) == 0 or len(arr2) == 0:
        raise ValueError("Örneklem grupları boş olamaz.")

    if np.var(arr1) == 0 and np.var(arr2) == 0:
        if np.mean(arr1) == np.mean(arr2):
            return 0.0, 1.0
        return (float(np.inf) if np.mean(arr1) > np.mean(arr2) else float(-np.inf)), 0.0

    t_stat, p_value = stats.ttest_ind(arr1, arr2)
    return float(t_stat), float(p_value)


# Açıklama: Büyü türleri ve başarı durumları arasındaki bağımsızlığı test eder.
# Input: contingency_table: List[List[int]]
# Örnek: [[10, 5], [6, 9]] (2x2 tablo)
# Output: (chi_stat: float, p_value: float)
# Örnek:
# perform_chi_square_test([[10, 5], [6, 9]]) → (1.20, 0.27)
def perform_chi_square_test(contingency_table):
    chi_stat, p_value, _, _ = stats.chi2_contingency(contingency_table)
    return float(chi_stat), float(p_value)


# Açıklama: 3 veya daha fazla büyü grubunun başarı oranlarını ANOVA testi ile karşılaştırır.
# Input: *groups: List[List[int]]
# Output: (f_stat: float, p_value: float)
# Örnek:
# perform_anova_test([1,2,3], [2,2,2], [3,3,3]) → (4.5, 0.03)
def perform_anova_test(*groups):
    if len(groups) < 2:
        raise ValueError("ANOVA testi için en az 2 grup gereklidir.")
    if any(len(group) == 0 for group in groups):
        raise ValueError("Gruplar boş olamaz.")

    all_vals = np.concatenate([np.asarray(group, dtype=float) for group in groups])
    if np.all(all_vals == all_vals[0]):
        return 0.0, 1.0

    f_stat, p_value = stats.f_oneway(*groups)
    return float(f_stat), float(p_value)


# Açıklama: Verilen başarı oranıyla n adet rastgele 1/0 sonucu döndürür.
# Input: n: int, success_rate: float (0-1 arası)
# Output: List[int]
# Örnek:
# generate_random_spell_results(5, 0.6) → [1,0,1,1,0]
def generate_random_spell_results(n, success_rate):
    if n < 0:
        raise ValueError("n negatif olamaz.")
    if not (0.0 <= success_rate <= 1.0):
        raise ValueError("success_rate 0 ile 1 arasında olmalıdır.")

    return np.random.binomial(1, success_rate, size=n).tolist()


# Açıklama: İki büyüyü Z-Test ve T-Test ile karşılaştırır ve sonucu döndürür.
# Input: spell1_results: List[int], spell2_results: List[int]
# Output: Dict (z ve t test sonuçları)
# Örnek:
# compare_spells([1,1,0], [0,0,1])  → {'z': (1.23, 0.21), 't': (1.10, 0.28)}
def compare_spells(spell1_results, spell2_results):
    z_result = perform_z_test(spell1_results, spell2_results)
    t_result = perform_t_test(spell1_results, spell2_results)
    return {
        "z": z_result,
        "t": t_result,
    }


# Açıklama: İki büyü arasındaki fark anlamlı mı (p<0.05)?
# Input: spell1_results, spell2_results, alpha
# Output: bool
# Örnek:
# is_spell_significant([1,1,1], [0,0,0], alpha=0.05) → True
def is_spell_significant(spell1_results, spell2_results, alpha=0.05):
    _, p_value = perform_z_test(spell1_results, spell2_results)
    return bool(p_value < alpha)


def generate_spell_summary_report(spell_results):
    """
    Bir büyünün deneme sonuçlarından kısa bir özet rapor üretir.

    Parametre:
    ----------
    spell_results : list[int]
        Tek bir büyünün deneme sonuçları. 1 = başarılı, 0 = başarısız.
        Örnek: [1, 0, 1]

    Fonksiyonun Görevi:
    -------------------
    - Toplam deneme sayısını,
    - Başarılı deneme sayısını,
    - Başarı oranını (başarılı / toplam)
    hesaplayıp tek satırlık bir metin olarak döndür.

    Dönüş:
    ------
    str
        Örnek: "Toplam Deneme: 3, Basarili: 2, Oran: 0.67"
        (Metinde "Toplam" kelimesi geçmeli.)
    """
    total = len(spell_results)
    successful = int(sum(spell_results))
    rate = calculate_mean_success_rate(spell_results)
    return f"Toplam Deneme: {total}, Basarili: {successful}, Oran: {rate:.2f}"
