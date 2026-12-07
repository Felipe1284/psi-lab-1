import numpy as np
import wfdb


FS = 360.0
REGISTROS_LIMPIOS = ["100", "101", "103"]
REGISTROS_DIFICILES = ["105", "108", "203"]
NIVELES_SNR_DB = [12, 6, 0]
SIMBOLOS_LATIDO = [
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r",
    "F", "e", "j", "n", "E", "/", "f", "Q", "?",
]


def cargar_datos(id_registro):
    """
    Carga una señal de ECG y sus anotaciones de latidos desde la base de datos PhysioNet.

    :param id_registro: Identificador único del registro en la base de datos.
    :return: Una tupla que contiene la señal de ECG y los índices de los latidos válidos (por ejemplo, id = "100").
    """

    registro = wfdb.rdrecord(id_registro, pn_dir="mitdb")
    anotaciones = wfdb.rdann(id_registro, "atr", pn_dir="mitdb")
    ecg_limpio = registro.p_signal[:, 0]

    picos_reales = []
    for muestra, simbolo in zip(anotaciones.sample, anotaciones.symbol):
        if simbolo in SIMBOLOS_LATIDO:
            picos_reales.append(muestra)

    return ecg_limpio, picos_reales


def cargar_ruidos():
    """
    Carga los registros de ruido de deriva de línea base (bw) y muscular (ma).

    :return: Tupla con las señales bw y ma, ambas como vectores unidimensionales.
    """

    ruido_bw = wfdb.rdrecord("bw", pn_dir="nstdb").p_signal[:, 0]
    ruido_ma = wfdb.rdrecord("ma", pn_dir="nstdb").p_signal[:, 0]
    return ruido_bw, ruido_ma


def ajustar_longitud(ruido, longitud):
    """
    Ajusta la longitud de un vector de ruido mediante el truncamiento
    o la repetición para garantizar que coincida con la cantidad de muestras
    de la señal de ECG.

    :param ruido: Vector de ruido de entrada.
    :param longitud: Cantidad de muestras deseadas.
    :return: Vector de ruido con la longitud exacta.
    """

    ruido = np.asarray(ruido, dtype=float)
    if ruido.size == 0:
        raise ValueError("La señal de ruido no puede estar vacia.")
    if ruido.size >= longitud:
        return ruido[:longitud]

    repeticiones = int(np.ceil(longitud / ruido.size))
    return np.tile(ruido, repeticiones)[:longitud]


def generar_interferencia_red(longitud):
    """
    Genera los tonos de 50 Hz y 150 Hz usados en la contaminación controlada.
    :param longitud: La longitud de la onda.
    :return:  Un número flotante (float) que correspondería a la interferencia de red.
    """

    tiempo = np.arange(longitud) / FS
    return 0.5 * np.sin(2.0 * np.pi * 50.0 * tiempo) + 0.25 * np.sin(
        2.0 * np.pi * 150.0 * tiempo
    )


def contaminar_ecg(ecg_limpio, bw, ma, snr_objetivo_db):
    """
    Contamina una señal de ECG limpia añadiendo ruido para alcanzar
    un SNR objetivo en decibelios.

    :param ecg_limpio: Señal de ECG original sin ruido.
    :param bw: Señal de ruido bw.
    :param ma: Señal de ruido ma.
    :param snr_objetivo_db: Relación señal-ruido deseada expresada en decibelios (dB).
    :return: Señal de ECG contaminada con el nivel de ruido controlado.
    """

    ecg_limpio = np.asarray(ecg_limpio, dtype=float)
    n = len(ecg_limpio)
    bw_ajustado = ajustar_longitud(bw, n)
    ma_ajustado = ajustar_longitud(ma, n)

    interferencia_red = generar_interferencia_red(n)
    ruido_total = bw_ajustado + ma_ajustado + interferencia_red

    potencia_ecg = np.mean(ecg_limpio**2)
    potencia_ruido = np.mean(ruido_total**2)
    factor_escala = np.sqrt(potencia_ecg
                            / (potencia_ruido * 10.0 ** (snr_objetivo_db / 10.0)))
    return ecg_limpio + factor_escala * ruido_total