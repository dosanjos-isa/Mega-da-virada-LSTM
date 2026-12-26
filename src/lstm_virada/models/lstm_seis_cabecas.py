"""Modelo M5 — LSTM de 6 cabeças (Produto Posicional / Pseudo-likelihood).

Implementa o modelo definido em spec/math_spec.md §4.6:

Arquitetura de referência:
    sequência (W, 61) → LSTM(128, return_sequences=True)
    → Dropout(0.2) → LSTM(64) → concat(alvo_virada)
    → Dense(128, relu) → 6 × Dense(60, softmax)

Duas variantes:
- M5-SET: treinada com -sum_j log P_j(d_j) + log Z (likelihood de conjunto).
  Comparável com M1, M2, B2a, B2b por NLL de conjunto.
- M5-CCE: treinada com soma de 6 CCEs (pseudo-likelihood).
  Comparável apenas com B2a-CCE.

Cobre: ADR-002 (M5 como ablacao), math_spec.md §4.6.
P1-05: implementacao do M5.
"""

from __future__ import annotations

from pathlib import Path

from typing import Final

import numpy as np
import tensorflow as tf
from tensorflow import keras

NUM_CLASSES: Final[int] = 60
NUM_DEZENAS_JOGO: Final[int] = 6

VARIANTE_SET = "set"  # Likelihood de conjunto
VARIANTE_CCE = "cce"  # Pseudo-likelihood (soma de CCEs)


class LSTMSeisCabecasError(ValueError):
    """Excecao levantada quando o modelo LSTM de 6 cabecas encontra dados invalidos."""


class LSTMSeisCabecas:
    """Modelo LSTM de 6 cabecas para o Mega da Virada.

    Produz 6 distribuicoes softmax independentes, uma por posição ordenada
    d1 < d2 < ... < d6. Cada cabeça é condicionada apenas no histórico (não
    no prefixo de dezenas já escolhidas), então é um modelo M3 (produto
    posicional), não um modelo PL sequencial.

    Duas variantes de treino:
    - VARIANTE_SET: maximiza a log-verossimilhança de conjunto
      (-sum_j log P_j(d_j) + log Z). Comparável por NLL com M1/M2.
    - VARIANTE_CCE: maximiza a pseudo-likelihood (soma de CCEs).
      Comparável apenas com B2a-CCE.
    """

    def __init__(
        self,
        variante: str = VARIANTE_SET,
        num_classes: int = NUM_CLASSES,
        num_dezenas_jogo: int = NUM_DEZENAS_JOGO,
        window_size: int = 20,
    ) -> None:
        if variante not in (VARIANTE_SET, VARIANTE_CCE):
            raise LSTMSeisCabecasError(
                f"Variante invalida: '{variante}. Use '{VARIANTE_SET}' ou '{VARIANTE_CCE}'."
            )

        self._variante = variante
        self._N = int(num_classes)
        self._k = int(num_dezenas_jogo)
        self._window_size = int(window_size)
        self._modelo: keras.Model | None = None
        self._esta_ajustado = False

    # ------------------------------------------------------------------
    # Construção da rede
    # ------------------------------------------------------------------
    def _construir_rede(self) -> keras.Model:
        """Constrói a rede Keras para o M5 (arquitetura de referência v1)."""
        entrada_seq = keras.layers.Input(
            shape=(self._window_size, 61), name="entrada_seq"
        )
        entrada_static = keras.layers.Input(shape=(1,), name="entrada_static")

        x = keras.layers.LSTM(128, return_sequences=True)(entrada_seq)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.LSTM(64)(x)
        x = keras.layers.Concatenate()([x, entrada_static])
        x = keras.layers.Dense(128, activation="relu")(x)

        # 6 cabeças softmax independentes, uma por posição ordenada
        cabecas = []
        for j in range(self._k):
            cabeca = keras.layers.Dense(
                self._N, activation="softmax", name=f"cabeca_{j + 1}"
            )(x)
            cabecas.append(cabeca)

        # Empilha as cabecas em um único tensor de saída (batch, k, N)
        saida = keras.layers.Concatenate(axis=1)(
            [keras.layers.Reshape((1, self._N))(c) for c in cabecas]
        )

        modelo = keras.Model(
            inputs=[entrada_seq, entrada_static],
            outputs=saida,
        )
        return modelo

    def _obter_ou_construir_rede(self) -> keras.Model:
        """Retorna a rede, construindo-a se necessário."""
        if self._modelo is None:
            self._modelo = self._construir_rede()
        return self._modelo

    # ------------------------------------------------------------------
    # Perdas customizadas
    # ------------------------------------------------------------------
    def _perda_cce(self, y_true, y_pred):
        """Soma de CCEs das 6 cabecas (pseudo-likelihood, M5-CCE).

        y_true: (batch, k) indices zero-based
        y_pred: (batch, k, N) probabilidades de cada cabeca

        Retorna perda por amostra (batch,), sem reduzir a escalar, para que
        sample_weight do Keras pondere por sorteio.
        """
        y = tf.cast(y_true, tf.int32)
        perda_total = tf.zeros((tf.shape(y)[0],), dtype=tf.float32)
        for j in range(self._k):
            perda_j = keras.losses.sparse_categorical_crossentropy(
                y[:, j], y_pred[:, j, :]
            )
            perda_total = perda_total + tf.cast(perda_j, tf.float32)
        return perda_total  # um valor por sorteio

    def _perda_conjunto_set(self, y_true, y_pred):
        """Log-verossimilhan?a de conjunto (M5-SET).

        log P(S) = sum_j log P_j(d_j) - log Z
        onde Z = soma sobre conjuntos crescentes de prod_j P_j(d_j),
        calculado por DP em O(k * N).

        y_true: (batch, k) indices zero-based
        y_pred: (batch, k, N) probabilidades de cada cabeca

        Retorna perda por amostra (batch,), sem reduzir a escalar, para que
        sample_weight do Keras pondere por sorteio.
        """
        y = tf.cast(y_true, tf.int32)
        k, N = self._k, self._N
        r = tf.range(N)
        p = tf.gather(y_pred, y, axis=2, batch_dims=2)
        soma = tf.reduce_sum(tf.math.log(p + 1e-12), axis=1)
        F = y_pred[:, 0, :] * tf.cast(r <= N - k, tf.float32)
        for j in range(1, k):
            mascara = tf.cast((r >= j) & (r <= N - (k - j)), tf.float32)
            F = y_pred[:, j, :] * tf.cumsum(F, axis=1, exclusive=True) * mascara
        log_z = tf.math.log(tf.reduce_sum(F, axis=1) + 1e-12)
        return -(soma - log_z)  # um valor por sorteio

    # ------------------------------------------------------------------
    # Treinamento
    # ------------------------------------------------------------------
    def treinar(
        self,
        dados: list[tuple[int, ...]],
        janelas: np.ndarray | None = None,
        alvos_virada: np.ndarray | None = None,
        epocas: int = 100,
        taxa_aprendizado: float = 1e-3,
        paciencia: int = 10,
        validacao_split: float = 0.1,
        sample_weight: np.ndarray | None = None,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        verbose: int = 1,
        seed: int | None = None,
    ) -> dict:
        """Treina o modelo M5.

        Args:
            dados: lista de conjuntos S_t (conjuntos-alvo).
            janelas: array (N, W, 61) com janelas de histórico.
            alvos_virada: array (N,) com flags de Virada.
            epocas: número máximo de épocas (padrão: 100).
            taxa_aprendizado: learning rate do Adam.
            paciencia: paciência do early stopping.
            validacao_split: fração de validação (usado apenas se x_val/y_val
                não forem fornecidos).
            sample_weight: pesos por amostra para o treino (shape (N,)).
            x_val: dados de validacao opcionais [x_seq, x_static]. Se fornecido,
                nao usa validacao_split do Keras.
            y_val: alvos de validacao (shape (N_val, k)).
            verbose: nível de verbosidade do Keras.

        Returns:
            Dicionário com histórico de treino.
        """
        if seed is not None:
            try:
                keras.utils.set_random_seed(int(seed))
            except Exception:
                np.random.seed(int(seed))
                tf.random.set_seed(int(seed))
        modelo = self._obter_ou_construir_rede()
        modelo.optimizer = keras.optimizers.Adam(learning_rate=taxa_aprendizado)

        n = len(dados)

        # Se janelas não fornecidas, gera dados sintéticos (apenas para teste)
        if janelas is None:
            janelas = (
                np.random.default_rng(42)
                .uniform(0, 1, size=(n, self._window_size, 61))
                .astype(np.float32)
            )
            if alvos_virada is None:
                alvos_virada = np.zeros(n, dtype=np.float32)

        alvos_virada = np.asarray(alvos_virada, dtype=np.float32).reshape(-1, 1)

        # Converte conjuntos-alvo para índices zero-based
        alvos_idx = np.array(
            [[d - 1 for d in S] for S in dados],
            dtype=np.int32,
        )

        # Escolhe a perda baseada na variante
        if self._variante == VARIANTE_SET:
            perda = self._perda_conjunto_set
        else:
            perda = self._perda_cce

        modelo.compile(
            optimizer=modelo.optimizer,
            loss=perda,
        )

        fit_kwargs: dict = {
            "x": [janelas, alvos_virada],
            "y": alvos_idx,
            "epochs": epocas,
            "verbose": verbose,
        }
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
            if sw.shape[0] != n:
                raise LSTMSeisCabecasError(f"sample_weight com tamanho {sw.shape[0]} != n_amostras {n}.")
            media = float(np.mean(sw))
            if media <= 0:
                raise LSTMSeisCabecasError("sample_weight com m?dia <= 0.")
            fit_kwargs["sample_weight"] = (sw / media).astype(np.float32)

        usar_validacao = (x_val is not None and y_val is not None) or (validacao_split and validacao_split > 0.0)
        if usar_validacao:
            early_stop = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=paciencia,
                restore_best_weights=True,
                mode="min",
            )
            reduce_lr = keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            )
            fit_kwargs["callbacks"] = [early_stop, reduce_lr]
        else:
            # Sem valida??o: sem early stopping baseado em val_loss.
            fit_kwargs["callbacks"] = []

        if x_val is not None and y_val is not None:
            # Validacao explicitamente fornecida (exclui Viradas, D-12)
            x_val_static = np.zeros((len(y_val), 1), dtype=np.float32)
            fit_kwargs["validation_data"] = ([x_val, x_val_static], y_val)
        elif validacao_split and validacao_split > 0.0:
            fit_kwargs["validation_split"] = validacao_split
        # else: sem valida??o (treino final)

        historico = modelo.fit(**fit_kwargs)

        self._esta_ajustado = True

        return {
            "loss": historico.history.get("loss", []),
            "val_loss": historico.history.get("val_loss", []),
        }

    # ------------------------------------------------------------------
    # Probabilidade de conjunto (avaliacao fora da amostra)
    # ------------------------------------------------------------------
    def _obter_P_para_janela(
        self,
        janela_x_seq: np.ndarray | None,
        janela_x_static: np.ndarray | None,
    ) -> np.ndarray:
        """Executa forward pass e retorna P_j (k, N) para uma janela.

        Args:
            janela_x_seq: array (1, W, 61) ou (W, 61). Se None, usa zeros.
            janela_x_static: array (1, 1) ou (1,). Se None, usa zeros.

        Returns:
            np.ndarray shape (k, N) com P_j(c) para cada posicao j.
        """
        rede = self._obter_ou_construir_rede()
        if janela_x_seq is None:
            janela_x_seq = np.zeros((1, self._window_size, 61), dtype=np.float32)
        elif janela_x_seq.ndim == 2:
            janela_x_seq = janela_x_seq[np.newaxis, :, :]
        if janela_x_static is None:
            janela_x_static = np.zeros((1, 1), dtype=np.float32)
        elif janela_x_static.ndim == 1:
            janela_x_static = janela_x_static[np.newaxis, :]

        previsoes = rede.predict(
            [janela_x_seq, janela_x_static], verbose=0
        )  # (1, k, N)
        P = previsoes[0]  # (k, N)
        return P

    def _calcular_log_Z(self, P: np.ndarray) -> float:
        """Calcula log Z por DP para uma matriz P (k, N).

        Z = soma sobre d1<...<dk de prod_j P_j(d_j).
        """
        k = self._k
        N = self._N
        F = np.zeros((k, N), dtype=np.float64)

        max_c0 = N - k
        for c in range(0, max_c0 + 1):
            F[0, c] = P[0, c]

        for j in range(1, k):
            min_c = j
            max_c = N - (k - j)
            prefix_sum = 0.0
            for c in range(min_c, max_c + 1):
                prefix_sum += F[j - 1, c - 1]
                F[j, c] = P[j, c] * prefix_sum

        Z = float(np.sum(F[k - 1, :]))
        if Z <= 0:
            return float("-inf")
        return float(np.log(Z))

    def log_prob_conjunto(
        self,
        S: tuple[int, ...],
        janela_x_seq: np.ndarray | None = None,
        janela_x_static: np.ndarray | None = None,
    ) -> float:
        """Retorna log P_M3(S | historico) para M5-SET.

        log P(S) = sum_j log P_j(d_j) - log Z.

        Args:
            S: conjunto de 6 dezenas (ordenado).
            janela_x_seq: janela de inferencia (1, W, 61) ou (W, 61).
            janela_x_static: contexto estatico (1, 1).

        Returns:
            log P(S) como float.
        """
        if self._modelo is None:
            raise LSTMSeisCabecasError("Modelo nao treinado. Chame treinar() primeiro.")

        S_ordenado = tuple(sorted(int(d) for d in S))
        if len(S_ordenado) != self._k:
            raise LSTMSeisCabecasError(
                f"Conjunto deve conter exatamente {self._k} dezenas."
            )

        P = self._obter_P_para_janela(janela_x_seq, janela_x_static)  # (k, N)

        # sum_j log P_j(d_j)
        soma_log_p = 0.0
        for j, dez in enumerate(S_ordenado):
            p_val = P[j, int(dez) - 1]
            if p_val <= 0:
                return float("-inf")
            soma_log_p += np.log(p_val)

        log_Z = self._calcular_log_Z(P)
        if log_Z == float("-inf"):
            return float("-inf")

        return float(soma_log_p - log_Z)

    # ------------------------------------------------------------------
    # Propriedades
    # ------------------------------------------------------------------
    @property
    def variante(self) -> str:
        """Retorna a variante ('set' ou 'cce')."""
        return self._variante

    @property
    def esta_ajustado(self) -> bool:
        """Retorna True se o modelo foi treinado."""
        return self._esta_ajustado

    @property
    def rede(self) -> keras.Model | None:
        """Retorna o modelo Keras (se construido)."""
        return self._modelo

    def save(self, filepath: str | Path) -> None:
        """Salva a rede Keras treinada em disco."""
        if self._modelo is None:
            raise LSTMSeisCabecasError("Modelo nao treinado. Chame treinar() primeiro.")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self._modelo.save(str(filepath))

    @classmethod
    def load(
        cls,
        filepath: str | Path,
        *,
        variante: str = VARIANTE_SET,
        num_classes: int = NUM_CLASSES,
        num_dezenas_jogo: int = NUM_DEZENAS_JOGO,
        window_size: int = 20,
    ) -> "LSTMSeisCabecas":
        """Carrega um artefato Keras salvo e retorna wrapper pronto para infer?ncia."""
        path = Path(filepath)
        if not path.exists():
            raise LSTMSeisCabecasError(f"Artefato n?o encontrado: {path}")
        obj = cls(
            variante=variante,
            num_classes=num_classes,
            num_dezenas_jogo=num_dezenas_jogo,
            window_size=window_size,
        )
        is_weights = path.name.endswith(".weights.h5") or path.suffix == ".h5"
        try:
            if is_weights:
                obj._obter_ou_construir_rede()
                obj._modelo.load_weights(str(path))
            else:
                obj._modelo = keras.models.load_model(str(path), compile=False)
        except Exception as exc:
            raise LSTMSeisCabecasError(f"Falha ao carregar artefato Keras: {exc}") from exc
        # Inferir shape b?sica do modelo carregado quando poss?vel.
        try:
            inp = obj._modelo.inputs[0]
            if inp is not None and len(inp.shape) >= 3 and inp.shape[1] is not None:
                obj._window_size = int(inp.shape[1])
            out = obj._modelo.outputs[0]
            if out is not None and len(out.shape) == 3:
                if out.shape[1] is not None:
                    obj._k = int(out.shape[1])
                if out.shape[2] is not None:
                    obj._N = int(out.shape[2])
        except Exception:
            pass
        obj._esta_ajustado = True
        return obj
