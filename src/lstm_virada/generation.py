"""Módulo de geração de jogos da Mega da Virada.

Implementa a geração de conjuntos de 6 dezenas usando os modelos
probabilísticos (M0-M5) ou os baselines (B0-B3), com filtro de diversidade
e metadados imutáveis.

Contratos de amostragem (spec §21):

- M0/B0: uniforme sem reposição.
- M1/B2b e M2: amostragem Plackett-Luce sequencial (exata para PL) e
  amostragem recursiva exata de Fisher, respectivamente.
- M3 (= M5-SET por emenda E-001)/M5-CCE e B2a: amostragem *backward* exata
  pelo DP sobre a matriz de marginais posicionais ``P`` (k x N).
- M4: amostragem sequencial Plackett-Luce condicionada no prefixo, que é
  exata para a pseudo-likelihood sequencial do modelo; **não** usa o DP
  posicional (que amostraria outra distribuição).
- B1/B3: modelos pontuais - produzem um único conjunto; ``K > 1`` retorna
  parcial com ``saturated = True``.

A temperatura ``T`` é aplicada de forma matematicamente definida:

- família de pesos (M1, M2, M4, B2b): ``w_i ** (1 / T)``;
- família posicional (M3/M5, B2a): ``P_j(c) ** (1 / T)`` renormalizado.

Modelos sem interpretação compatível com temperatura (M0, B0, B1, B3)
rejeitam ``T != 1`` explicitamente.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from lstm_virada.baselines import (
    B1MaisFrequentes,
    B2aProdutoPosicional,
    B2bPLFrequenciaEmpirica,
    B3ConcursoAnterior,
)
from lstm_virada.models import (
    MODELOS_DISPONIVEIS,
    LSTMSeisCabecas,
    SeqPLModel,
    resolver_modelo,
)

NUM_CLASSES: Final[int] = 60
NUM_DEZENAS_JOGO: Final[int] = 6
DEFAULT_K: Final[int] = 10
DEFAULT_MAX_SHARED: Final[int] = 4
DEFAULT_MAX_ATTEMPTS_FACTOR: Final[int] = 100

#: Nomes aceitos pela geração. Coincide com `MODELOS_DISPONIVEIS` mais os
#: baselines que possuem rotina de amostragem definida.
MODELOS_GERACAO: Final[tuple[str, ...]] = (
    "M0",
    "M1",
    "M1-V",
    "M2",
    "M3",
    "M3-V",
    "M4",
    "M5-SET",
    "M5-CCE",
    "B0",
    "B1",
    "B2a",
    "B2b",
    "B3",
)

_MODELOS_UNIFORMES: Final[frozenset[str]] = frozenset({"M0", "B0"})
_MODELOS_PONTUAIS: Final[frozenset[str]] = frozenset({"B1", "B3"})
_MODELOS_PL: Final[frozenset[str]] = frozenset({"M1", "M1-V", "B2b"})
_MODELOS_FISHER: Final[frozenset[str]] = frozenset({"M2"})
_MODELOS_NEURAIS_POSICIONAIS: Final[frozenset[str]] = frozenset(
    {"M5-SET", "M5-CCE"}
)
_MODELOS_SEM_TEMPERATURA: Final[frozenset[str]] = _MODELOS_UNIFORMES | (
    _MODELOS_PONTUAIS
)

#: Mapa case-insensitive para o nome canônico ("B2A" -> "B2a").
_CANONICO: Final[dict[str, str]] = {m.upper(): m for m in MODELOS_GERACAO}


class GenerationError(ValueError):
    """Exceção levantada quando a geração de jogos encontra dados inválidos."""

    pass


@dataclass
class GenerationMetadata:
    """Metadados imutáveis de uma geração."""

    timestamp: str
    model_name: str
    model_hash: str | None
    dataset_hash: str | None
    config_hash: str | None
    commit: str | None
    seed: int
    strategy: str
    K: int
    diversity: int | None
    attempts: int
    saturated: bool
    games: list[list[int]]
    temperature: float = 1.0
    checkpoint: str | None = None
    janela_inicio: int | None = None
    janela_fim: int | None = None
    hash_inferencia_csv: str | None = None
    alvo_concurso: int | None = None


@dataclass
class GenerationResult:
    """Resultado de uma geração de jogos."""

    games: list[list[int]]
    metadata: GenerationMetadata


def _normalizar_janela(
    janela: Any,
) -> tuple[np.ndarray | None, np.ndarray | None, int | None]:
    """Normaliza a janela de inferência para ``(x_seq, x_static, alvo)``.

    Aceita o dicionário produzido por ``extract_latest_inference_window``
    (chaves ``x_seq``/``x_static``/``expected_target_concurso``), uma tupla
    ``(x_seq, x_static)`` ou diretamente ``x_seq``. ``x_seq`` deve ter shape
    ``(1, W, 61)`` ou ``(W, 61)``; ``x_static`` deve ter shape ``(1, 1)``.
    """
    if janela is None:
        return None, None, None

    alvo: int | None = None
    if isinstance(janela, dict):
        x_seq = janela.get("x_seq")
        x_static = janela.get("x_static")
        alvo_bruto = janela.get("expected_target_concurso")
        if alvo_bruto is not None:
            alvo = int(alvo_bruto)
    elif isinstance(janela, (tuple, list)) and len(janela) == 2:
        x_seq, x_static = janela
    else:
        x_seq, x_static = janela, None

    if x_seq is None:
        raise GenerationError(
            "Janela de inferência fornecida não contém 'x_seq'."
        )

    x_seq = np.asarray(x_seq, dtype=np.float32)
    if x_seq.ndim == 2:
        x_seq = x_seq[np.newaxis, :, :]
    if x_seq.ndim != 3 or x_seq.shape[0] != 1:
        raise GenerationError(
            "x_seq deve ter shape (1, W, 61) ou (W, 61); recebido "
            f"{tuple(x_seq.shape)}."
        )

    if x_static is not None:
        x_static = np.asarray(x_static, dtype=np.float32)
        if x_static.ndim == 1:
            x_static = x_static[np.newaxis, :]
        if x_static.ndim != 2 or x_static.shape[0] != 1:
            raise GenerationError(
                "x_static deve ter shape (1, 1) ou (1,); recebido "
                f"{tuple(x_static.shape)}."
            )

    return x_seq, x_static, alvo


class Generator:
    """Gerador de jogos da Mega da Virada.

    Suporta M0-M5 (com M3 resolvido para M5-SET, emenda E-001) e os
    baselines B0-B3. Modelos neurais (M3/M4/M5) exigem ``model`` e
    ``janela_inferencia``.
    """

    def __init__(
        self,
        model_name: str = "M0",
        model=None,
        seed: int = 42,
        temperature: float = 1.0,
        janela_inferencia: Any = None,
        concurso_alvo: int | None = None,
    ):
        nome = _CANONICO.get(str(model_name).upper())
        if nome is None:
            raise GenerationError(
                f"Modelo não suportado para geração: {model_name!r}. "
                f"Esperado um de {MODELOS_GERACAO}."
            )

        if not np.isfinite(temperature) or temperature <= 0.0:
            raise GenerationError(
                f"temperatura deve ser finita e > 0; recebido {temperature!r}."
            )
        if temperature != 1.0 and nome in _MODELOS_SEM_TEMPERATURA:
            raise GenerationError(
                f"Temperatura não é definida para {nome} (distribuição sem "
                "parâmetro compatível). Use T=1.0."
            )

        self.model_name = nome
        # M3 é alias explícito de M5-SET (E-001); o rótulo original é mantido.
        self.modelo_efetivo = (
            resolver_modelo(nome)
            if nome in MODELOS_DISPONIVEIS
            else nome
        )
        self.model = model
        self.seed = seed
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self._x_seq, self._x_static, alvo_janela = _normalizar_janela(
            janela_inferencia
        )
        self.concurso_alvo = (
            concurso_alvo if concurso_alvo is not None else alvo_janela
        )
        self._P_neural: np.ndarray | None = None
        self._validar_modelo()

    # ------------------------------------------------------------------
    # Validação do modelo fornecido
    # ------------------------------------------------------------------
    def _validar_modelo(self) -> None:
        efetivo = self.modelo_efetivo

        if efetivo in _MODELOS_UNIFORMES:
            return

        if self.model is None:
            raise GenerationError(
                f"O modelo {self.model_name} exige um objeto `model` "
                "carregado de um artefato treinado."
            )

        if efetivo in _MODELOS_PONTUAIS:
            if efetivo == "B1" and not isinstance(self.model, B1MaisFrequentes):
                raise GenerationError(
                    "B1 exige B1MaisFrequentes ajustado."
                )
            if efetivo == "B3" and not isinstance(self.model, B3ConcursoAnterior):
                raise GenerationError(
                    "B3 exige B3ConcursoAnterior ajustado."
                )
            if efetivo == "B1" and self.model._conjunto is None:
                raise GenerationError("B1 não foi ajustado. Chame ajustar().")
            if efetivo == "B3":
                if not self.model._concurso_para_dezenas:
                    raise GenerationError("B3 não foi ajustado.")
                if self.concurso_alvo is None:
                    raise GenerationError(
                        "B3 requer o número do concurso alvo "
                        "(concurso_alvo ou expected_target_concurso da janela)."
                    )
            return

        if efetivo == "B2a":
            if not isinstance(self.model, B2aProdutoPosicional):
                raise GenerationError("B2a exige B2aProdutoPosicional.")
            if self.model._P_j is None:
                raise GenerationError("B2a não foi ajustado. Chame ajustar().")
            return

        if efetivo in _MODELOS_PL or efetivo in _MODELOS_FISHER:
            if efetivo == "B2b" and not isinstance(
                self.model, B2bPLFrequenciaEmpirica
            ):
                raise GenerationError("B2b exige B2bPLFrequenciaEmpirica ajustado.")
            if efetivo == "B2b" and self.model._w is None:
                raise GenerationError("B2b não foi ajustado. Chame ajustar().")
            self._validar_vetor_pesos()
            return

        if efetivo == "M4":
            if not isinstance(self.model, SeqPLModel):
                raise GenerationError("M4 exige SeqPLModel.")
            self._exigir_janela()
            foi_injetado = "_obter_pesos_para_janela" in self.model.__dict__
            if not foi_injetado and not bool(getattr(self.model, "_esta_ajustado", False)):
                raise GenerationError(
                    "M4 n?o est? treinado/carregado. Carregue um checkpoint treinado (sem fallback silencioso)."
                )
            return

        if efetivo in _MODELOS_NEURAIS_POSICIONAIS:
            if not isinstance(self.model, LSTMSeisCabecas):
                raise GenerationError(
                    f"{self.model_name} exige LSTMSeisCabecas. "
                    "O M3 ? alias expl?cito de M5-SET (emenda E-001); o "
                    "produto posicional emp?rico ? o baseline B2a."
                )
            self._exigir_janela()
            foi_injetado = "_obter_P_para_janela" in self.model.__dict__
            if not foi_injetado and not bool(getattr(self.model, "_esta_ajustado", False)):
                raise GenerationError(
                    f"{self.model_name} n?o est? treinado. Carregue um modelo treinado."
                )
            return

        raise GenerationError(f"Sem rotina de geração para {self.model_name}.")

    def _exigir_janela(self) -> None:
        if self._x_seq is None:
            raise GenerationError(
                f"O modelo {self.model_name} exige `janela_inferencia` "
                "(x_seq/x_static) para o forward pass neural."
            )

    # ------------------------------------------------------------------
    # Pesos e temperatura
    # ------------------------------------------------------------------
    def _vetor_pesos(self) -> np.ndarray:
        try:
            w = (
                self.model._w
                if self.modelo_efetivo == "B2b"
                else self.model.pesos
            )
        except ValueError as exc:
            raise GenerationError(
                f"Modelo {self.model_name} não está ajustado: {exc}"
            ) from exc
        if w is None:
            raise GenerationError(
                f"Modelo {self.model_name} não está ajustado (sem pesos)."
            )
        w = np.asarray(w, dtype=np.float64).ravel()
        if w.size != NUM_CLASSES:
            raise GenerationError(
                f"Esperados {NUM_CLASSES} pesos; recebidos {w.size}."
            )
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise GenerationError(
                "Pesos devem ser finitos e estritamente positivos."
            )
        return w

    def _validar_vetor_pesos(self) -> None:
        self._vetor_pesos()

    def _temperar_pesos(self, w: np.ndarray) -> np.ndarray:
        """Aplica ``w ** (1/T)`` mantendo a escala controlada."""
        if self.temperature == 1.0:
            return w
        w_t = np.power(w, 1.0 / self.temperature)
        media = float(np.mean(w_t))
        if not np.isfinite(media) or media <= 0.0:
            raise GenerationError(
                "Temperatura produziu pesos não finitos; verifique T e os pesos."
            )
        return w_t / media

    def _temperar_matriz(self, P: np.ndarray) -> np.ndarray:
        """Aplica ``P_j(c) ** (1/T)`` e renormaliza cada linha."""
        P = np.asarray(P, dtype=np.float64)
        if P.ndim != 2:
            raise GenerationError(
                f"Matriz posicional deve ser 2-D; recebido {P.ndim}-D."
            )
        if not np.all(np.isfinite(P)) or np.any(P < 0.0):
            raise GenerationError(
                "Matriz posicional contém valores não finitos ou negativos."
            )
        if self.temperature == 1.0:
            return P
        Q = np.power(P, 1.0 / self.temperature)
        somas = Q.sum(axis=1, keepdims=True)
        if np.any(somas <= 0.0):
            raise GenerationError(
                "Temperatura produziu linhas sem massa de probabilidade."
            )
        return Q / somas

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def generate(
        self,
        K: int = DEFAULT_K,
        max_shared_numbers: int = DEFAULT_MAX_SHARED,
        max_attempts_factor: int = DEFAULT_MAX_ATTEMPTS_FACTOR,
        dataset_hash: str | None = None,
        config_hash: str | None = None,
        commit: str | None = None,
        model_hash: str | None = None,
        checkpoint: str | None = None,
        janela_inicio: int | None = None,
        janela_fim: int | None = None,
        hash_inferencia_csv: str | None = None,
        alvo_concurso: int | None = None,
    ) -> GenerationResult:
        """Gera K jogos válidos.

        Args:
            K: Número de jogos a gerar.
            max_shared_numbers: Máximo de dezenas compartilhadas entre
                quaisquer dois jogos do portfólio.
            max_attempts_factor: Fator multiplicativo para o limite de
                tentativas antes de declarar saturação.
            dataset_hash: Hash do dataset usado.
            config_hash: Hash da configuração usada.
            commit: Hash do commit Git.
            model_hash: Hash do modelo/artefato usado.

        Returns:
            GenerationResult com os jogos e metadados.
        """
        if K <= 0:
            raise GenerationError("K deve ser maior que zero.")
        if max_shared_numbers < 0 or max_shared_numbers > NUM_DEZENAS_JOGO:
            raise GenerationError(
                f"max_shared_numbers deve estar entre 0 e {NUM_DEZENAS_JOGO}."
            )
        if max_attempts_factor <= 0:
            raise GenerationError("max_attempts_factor deve ser > 0.")

        # Modelos pontuais produzem um único conjunto determinístico.
        alvo = 1 if self.modelo_efetivo in _MODELOS_PONTUAIS else K
        max_attempts = max_attempts_factor * alvo
        games: list[list[int]] = []
        attempts = 0

        while len(games) < alvo and attempts < max_attempts:
            attempts += 1
            game = self._sample_one_game()
            if self._is_diverse(game, games, max_shared_numbers):
                games.append(sorted(int(d) for d in game))

        saturado = len(games) < K

        metadata = GenerationMetadata(
            timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            model_name=self.model_name,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            config_hash=config_hash,
            commit=commit,
            seed=self.seed,
            strategy=self.modelo_efetivo,
            K=K,
            diversity=max_shared_numbers,
            attempts=attempts,
            saturated=saturado,
            games=games,
            temperature=self.temperature,
            checkpoint=checkpoint,
            janela_inicio=janela_inicio,
            janela_fim=janela_fim,
            hash_inferencia_csv=hash_inferencia_csv,
            alvo_concurso=alvo_concurso,
        )

        return GenerationResult(games=games, metadata=metadata)

    # ------------------------------------------------------------------
    # Dispatcher
    # ------------------------------------------------------------------
    def _sample_one_game(self) -> list[int]:
        """Amostra um único conjunto de 6 dezenas."""
        efetivo = self.modelo_efetivo

        if efetivo in _MODELOS_UNIFORMES:
            return self._sample_uniform()
        if efetivo in _MODELOS_PL:
            return self._sample_pl(self._temperar_pesos(self._vetor_pesos()))
        if efetivo in _MODELOS_FISHER:
            return self._sample_fisher(
                self._temperar_pesos(self._vetor_pesos())
            )
        if efetivo == "B2a":
            return self._sample_positional(
                self._temperar_matriz(self.model._P_j)
            )
        if efetivo == "B1":
            return [int(d) for d in self.model.conjunto_predito()]
        if efetivo == "B3":
            assert self.concurso_alvo is not None
            return [
                int(d)
                for d in self.model.predizer_para_concurso(self.concurso_alvo)
            ]
        if efetivo == "M4":
            return self._sample_seq_pl()
        if efetivo in _MODELOS_NEURAIS_POSICIONAIS:
            return self._sample_positional(
                self._temperar_matriz(self._matriz_posicional_neural())
            )

        raise GenerationError(f"Sem rotina de amostragem para {self.model_name}.")

    # ------------------------------------------------------------------
    # Amostradores
    # ------------------------------------------------------------------
    def _sample_uniform(self) -> list[int]:
        """Amostra 6 dezenas uniformes sem reposição."""
        return sorted(
            self.rng.choice(NUM_CLASSES, size=NUM_DEZENAS_JOGO, replace=False) + 1
        )

    def _sample_pl(self, w: np.ndarray) -> list[int]:
        """Amostragem sequencial Plackett-Luce (exata para PL)."""
        disponiveis = np.arange(NUM_CLASSES)
        pesos = np.asarray(w, dtype=np.float64).copy()
        escolhidos: list[int] = []

        for _ in range(NUM_DEZENAS_JOGO):
            total = float(pesos.sum())
            if total <= 0.0:
                raise GenerationError("Massa de pesos esgotada na amostragem PL.")
            probs = pesos / total
            idx = int(self.rng.choice(len(disponiveis), p=probs))
            escolhidos.append(int(disponiveis[idx]) + 1)
            disponiveis = np.delete(disponiveis, idx)
            pesos = np.delete(pesos, idx)

        return sorted(escolhidos)

    def _sample_fisher(self, w: np.ndarray) -> list[int]:
        """Amostragem recursiva exata para M2 (Fisher), spec §21.2."""
        n = len(w)
        k = NUM_DEZENAS_JOGO
        w = np.asarray(w, dtype=np.float64)
        w = w / np.sum(w)

        def calcular_e_k(w_sub: np.ndarray, k_sub: int) -> float:
            e = np.zeros(k_sub + 1, dtype=np.float64)
            e[0] = 1.0
            for i in range(len(w_sub)):
                wi = w_sub[i]
                for j in range(min(i + 1, k_sub), 0, -1):
                    e[j] += wi * e[j - 1]
            return float(e[k_sub])

        escolhidos: list[int] = []
        indices_restantes = list(range(n))
        pesos_restantes = w.copy()
        k_restante = k

        while k_restante > 0 and indices_restantes:
            e_k = calcular_e_k(pesos_restantes, k_restante)
            if e_k <= 0.0:
                break
            pesos_amostragem = []
            for idx in range(len(indices_restantes)):
                wi = pesos_restantes[idx]
                w_sem_i = np.delete(pesos_restantes, idx)
                e_km1 = calcular_e_k(w_sem_i, k_restante - 1)
                pesos_amostragem.append(wi * e_km1 / (k_restante * e_k))
            total = float(sum(pesos_amostragem))
            if total <= 0.0:
                break
            probs = np.asarray(pesos_amostragem, dtype=np.float64) / total
            idx = int(self.rng.choice(len(indices_restantes), p=probs))
            escolhidos.append(indices_restantes[idx] + 1)
            indices_restantes.pop(idx)
            pesos_restantes = np.delete(pesos_restantes, idx)
            k_restante -= 1

        if len(escolhidos) != k:
            raise GenerationError(
                "Amostragem de Fisher não produziu 6 dezenas distintas."
            )
        return sorted(escolhidos)

    def _matriz_posicional_neural(self) -> np.ndarray:
        """Obtém (e cacheia) a matriz P (k x N) da rede neural posicional."""
        if self._P_neural is not None:
            return self._P_neural
        assert self._x_seq is not None
        P = self.model._obter_P_para_janela(self._x_seq, self._x_static)
        self._P_neural = np.asarray(P, dtype=np.float64)
        return self._P_neural

    def _sample_seq_pl(self) -> list[int]:
        """Amostragem sequencial Plackett-Luce para M4.

        A probabilidade sequencial do M4 é
        ``P_ord(pi) = prod_j w_{j, pi_j} / (W_j - soma_{l<j} w_{j, pi_l})``.
        Amostrar cada passo com essa normalização reproduz exatamente a
        pseudo-likelihood do modelo; o DP posicional amostraria outra
        distribuição e por isso não é usado aqui.
        """
        assert self._x_seq is not None
        W = self.model._obter_pesos_para_janela(self._x_seq, self._x_static)
        W = np.asarray(W, dtype=np.float64)
        if W.shape != (NUM_DEZENAS_JOGO, NUM_CLASSES):
            raise GenerationError(
                "Pesos do M4 devem ter shape "
                f"({NUM_DEZENAS_JOGO}, {NUM_CLASSES}); recebido {W.shape}."
            )
        if not np.all(np.isfinite(W)) or np.any(W < 0.0):
            raise GenerationError("Pesos do M4 contêm valores inválidos.")
        if self.temperature != 1.0:
            W = np.power(W, 1.0 / self.temperature)

        usados: set[int] = set()
        escolhidos: list[int] = []
        for j in range(NUM_DEZENAS_JOGO):
            disponiveis = [i for i in range(NUM_CLASSES) if i not in usados]
            pesos = W[j, disponiveis]
            total = float(pesos.sum())
            if total <= 0.0:
                raise GenerationError(
                    f"M4: massa de pesos nula no passo {j + 1}."
                )
            probs = pesos / total
            idx = int(self.rng.choice(len(disponiveis), p=probs))
            escolhido = disponiveis[idx]
            usados.add(escolhido)
            escolhidos.append(escolhido + 1)

        return sorted(escolhidos)

    def _sample_positional(self, P: np.ndarray) -> list[int]:
        """Amostragem backward exata pelo DP (spec §21.3)."""
        P = np.asarray(P, dtype=np.float64)
        if P.shape != (NUM_DEZENAS_JOGO, NUM_CLASSES):
            raise GenerationError(
                "Matriz posicional deve ter shape "
                f"({NUM_DEZENAS_JOGO}, {NUM_CLASSES}); recebido {P.shape}."
            )
        return self._backward_sample(P)

    def _backward_sample(self, P: np.ndarray) -> list[int]:
        """Amostragem backward exata por DP (spec §21.3).

        Produz um conjunto S com probabilidade exata
        ``prod_j P_j(d_j) / Z``, onde Z normaliza sobre conjuntos crescentes.
        """
        k = P.shape[0]
        N = P.shape[1]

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
        if Z <= 0.0:
            raise GenerationError("Z calculado é zero; não é possível amostrar.")

        last_probs = F[k - 1, :] / Z
        last_valid = np.where(last_probs > 0.0)[0]
        if len(last_valid) == 0:
            raise GenerationError("Nenhuma dezena válida para a última posição.")
        escolhido_c = int(self.rng.choice(last_valid, p=last_probs[last_valid]))
        chosen = [escolhido_c + 1]

        for j in range(k - 2, -1, -1):
            limite_superior = chosen[-1] - 2
            c_min = j
            c_max = min(limite_superior, N - (k - j))
            if c_max < c_min:
                raise GenerationError(
                    f"DP posicional sem candidatos válidos na posição {j + 1}."
                )

            pos_probs = F[j, c_min : c_max + 1]
            total = float(np.sum(pos_probs))
            if total <= 0.0:
                raise GenerationError(
                    f"DP posicional com massa nula na posição {j + 1}."
                )
            pos_probs = pos_probs / total
            escolhido_idx = int(self.rng.choice(len(pos_probs), p=pos_probs))
            chosen.append(c_min + escolhido_idx + 1)

        chosen.sort()
        return chosen

    def _is_diverse(
        self,
        candidate: list[int],
        existing: list[list[int]],
        max_shared: int,
    ) -> bool:
        """Verifica se o candidato respeita o filtro de diversidade."""
        cand_set = set(candidate)
        for existing_game in existing:
            if len(cand_set & set(existing_game)) > max_shared:
                return False
        return True


def generate_from_model(
    model,
    model_name: str,
    K: int = DEFAULT_K,
    max_shared_numbers: int = DEFAULT_MAX_SHARED,
    seed: int = 42,
    dataset_hash: str | None = None,
    config_hash: str | None = None,
    commit: str | None = None,
    model_hash: str | None = None,
    janela_inferencia: Any = None,
    temperature: float = 1.0,
    concurso_alvo: int | None = None,
    checkpoint: str | None = None,
    janela_inicio: int | None = None,
    janela_fim: int | None = None,
    hash_inferencia_csv: str | None = None,
    alvo_concurso: int | None = None,
) -> GenerationResult:
    """Função de conveniência para gerar jogos com um modelo."""
    generator = Generator(
        model_name=model_name,
        model=model,
        seed=seed,
        temperature=temperature,
        janela_inferencia=janela_inferencia,
        concurso_alvo=concurso_alvo,
    )
    return generator.generate(
        K=K,
        max_shared_numbers=max_shared_numbers,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        commit=commit,
        model_hash=model_hash,
        checkpoint=checkpoint,
        janela_inicio=janela_inicio,
        janela_fim=janela_fim,
        hash_inferencia_csv=hash_inferencia_csv,
        alvo_concurso=alvo_concurso,
    )


def _to_json_serializable(obj: Any) -> Any:
    """Converte tipos numpy (np.int64, np.float64, etc.) para tipos nativos."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, list):
        return [_to_json_serializable(item) for item in obj]
    if isinstance(obj, tuple):
        return [_to_json_serializable(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_serializable(v) for k, v in obj.items()}
    return obj


def save_generation(
    result: GenerationResult,
    output_dir: Path = Path("artifacts/generations"),
) -> Path:
    """Salva uma geração como arquivo JSON imutável."""
    output_dir.mkdir(parents=True, exist_ok=True)

    ts = result.metadata.timestamp.replace(":", "-").replace(".", "-")
    content_hash = hashlib.sha256(
        json.dumps(_to_json_serializable(result.games), sort_keys=True).encode()
    ).hexdigest()[:8]
    filepath = output_dir / f"{ts}_{content_hash}.json"

    data = {
        "criado_em": result.metadata.timestamp,
        "modelo": result.metadata.model_name,
        "hash_modelo": result.metadata.model_hash,
        "hash_dataset": result.metadata.dataset_hash,
        "hash_config": result.metadata.config_hash,
        "commit": result.metadata.commit,
        "checkpoint": result.metadata.checkpoint,
        "seed": result.metadata.seed,
        "estrategia": result.metadata.strategy,
        "K": result.metadata.K,
        "diversidade": result.metadata.diversity,
        "tentativas": result.metadata.attempts,
        "saturado": result.metadata.saturated,
        "temperatura": result.metadata.temperature,
        "janela_inicio": result.metadata.janela_inicio,
        "janela_fim": result.metadata.janela_fim,
        "janela": (f"{result.metadata.janela_inicio}-{result.metadata.janela_fim}" if result.metadata.janela_inicio and result.metadata.janela_fim else None),
        "hash_inferencia_csv": result.metadata.hash_inferencia_csv,
        "alvo_concurso": result.metadata.alvo_concurso,
        "jogos": _to_json_serializable(result.metadata.games),
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return filepath



def save_generation_csv(
    result: GenerationResult,
    output_dir: Path = Path("artifacts/generations"),
    *,
    stem: str | None = None,
) -> Path:
    """Salva os jogos gerados em CSV (uma linha por jogo)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if stem is None:
        ts = result.metadata.timestamp.replace(":", "-").replace(".", "-")
        content_hash = hashlib.sha256(
            json.dumps(_to_json_serializable(result.games), sort_keys=True).encode()
        ).hexdigest()[:8]
        stem = f"{ts}_{content_hash}"
    filepath = output_dir / f"{stem}.csv"
    header = ["jogo", "d1", "d2", "d3", "d4", "d5", "d6", "modelo", "seed", "checkpoint", "janela", "hash_inferencia_csv"]
    lines = [",".join(header)]
    janela = f"{result.metadata.janela_inicio}-{result.metadata.janela_fim}" if result.metadata.janela_inicio and result.metadata.janela_fim else ""
    for i, jogo in enumerate(result.games, 1):
        nums = [str(int(d)) for d in jogo]
        row = [str(i), *nums, str(result.metadata.model_name), str(result.metadata.seed), str(result.metadata.checkpoint or ""), janela, str(result.metadata.hash_inferencia_csv or "")]
        lines.append(",".join(row))
    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return filepath


def export_generation(
    result: GenerationResult,
    output_dir: Path = Path("artifacts/generations"),
    *,
    formats: tuple[str, ...] = ("json", "csv"),
) -> dict[str, Path]:
    """Exporta a gera??o em JSON e/ou CSV. Retorna mapa formato->caminho."""
    out: dict[str, Path] = {}
    json_path = None
    if "json" in formats:
        json_path = save_generation(result, output_dir)
        out["json"] = json_path
    if "csv" in formats:
        stem = json_path.stem if json_path is not None else None
        out["csv"] = save_generation_csv(result, output_dir, stem=stem)
    return out

def load_generation(filepath: Path) -> GenerationResult:
    """Carrega uma geração salva."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    metadata = GenerationMetadata(
        timestamp=data.get("timestamp", data.get("criado_em", "")),
        model_name=data.get("model_name", data.get("modelo", "")),
        model_hash=data.get("model_hash", data.get("hash_modelo")),
        dataset_hash=data.get("dataset_hash", data.get("hash_dataset")),
        config_hash=data.get("config_hash", data.get("hash_config")),
        commit=data.get("commit"),
        seed=data["seed"],
        strategy=data.get("strategy", data.get("estrategia", "")),
        K=data["K"],
        diversity=data.get("diversity", data.get("diversidade")),
        attempts=data.get("attempts", data.get("tentativas", 0)),
        saturated=data.get("saturated", data.get("saturado", False)),
        games=data.get("games", data.get("jogos", [])),
        temperature=data.get("temperatura", 1.0),
        checkpoint=data.get("checkpoint"),
        janela_inicio=data.get("janela_inicio"),
        janela_fim=data.get("janela_fim"),
        hash_inferencia_csv=data.get("hash_inferencia_csv"),
        alvo_concurso=data.get("alvo_concurso"),
    )

    return GenerationResult(games=metadata.games, metadata=metadata)
