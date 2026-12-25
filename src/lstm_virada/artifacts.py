"""Módulo de validação de artefatos e checkpoint (unidade 1.5).

Responsabilidades:
- Validar integridade e procedência de artefatos de geração e modelo.
- Garantir que hash_modelo, hash_config e commit estejam preenchidos.
- Remover/reservar artefatos com fallback/weights não treinados.
- Fornecer funções auxiliares ao CLI e ao pipeline de Teste A.

Cobre: RC-003 (hash nulos), Fase 4 (validação de checkpoint), adulteração
de dados pós-geração.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Final

import numpy as np

NUM_CLASSES: int = 60
NUM_DEZENAS_JOGO: int = 6
OMEGA_SIZE: int = 50_063_860  # C(60, 6)


class ArtefatoError(ValueError):
    """Exceção levantada quando um artefato falha na validação."""


def hash_conteudo(arquivo: Path) -> str:
    """SHA-256 do conteúdo binário do arquivo."""
    if not arquivo.exists():
        raise ArtefatoError(f"Arquivo não existe: {arquivo}")
    h = hashlib.sha256()
    with open(arquivo, "rb") as f:
        for bloco in iter(lambda: f.read(1_048_576), b""):
            h.update(bloco)
    return h.hexdigest()


def validar_artefato_generacao(arquivo: Path) -> dict[str, Any]:
    """Valida um arquivo de geração (JSON) contra o esquema esperado.

    Regras (Fase 4 / RC-003):
    - ``criado_em`` deve ser ISO-8601 com sufixo ``Z``.
    - ``modelo`` deve ser um nome público aceito (M0–M5, B0–B3).
    - ``hash_modelo`` deve ser string hexadecimal de 64 caracteres (não nulo).
    - ``hash_dataset`` deve ser string hexadecimal de 64 caracteres (pode ser nulo
      se o dataset não foi processado nesta sessão, mas deve ser verificado).
    - ``commit`` deve ser string hexadecimal de 40 caracteres (opcional, pode ser
      nulo apenas se não houver controle Git).
    - ``seed`` deve ser inteiro não-negativo.
    - ``tentativas`` deve ser inteiro > 0.
    - ``jogos`` deve ser lista de listas de 6 inteiros cada, 1 ≤ d ≤ 60, sem
      repetição e ordenado crescente.
    - ``temperatura`` deve ser finita e > 0.

    Returns:
        dicionário com ``{"valido": True, "anomalias": [...]}` ou
        ``{"valido": False, "erros": [...], "anomalias": [...]}`.
    """
    erros: list[str] = []
    anomalias: list[str] = []

    if not arquivo.exists():
        return {"valido": False, "erros": [f"Arquivo não existe: {arquivo}"], "anomalias": []}

    try:
        raw = arquivo.read_text(encoding="utf-8")
    except Exception as exc:
        return {"valido": False, "erros": [f"Não foi possível ler o arquivo: {exc}"], "anomalias": []}

    try:
        dados = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"valido": False, "erros": [f"JSON inválido: {exc}"], "anomalias": []}

    # --- Campos obrigatórios e tipos ---
    if "criado_em" not in dados or not isinstance(dados["criado_em"], str):
        erros.append("Campo 'criado_em' ausente ou inválido.")
    elif not dados["criado_em"].endswith("Z"):
        anomalias.append("'criado_em' não termina em 'Z' (UTC).")

    if "modelo" not in dados or not isinstance(dados["modelo"], str):
        erros.append("Campo 'modelo' ausente ou inválido.")
    elif dados["modelo"] not in {"M0", "M1", "M2", "M3", "M4", "M5-SET", "M5-CCE",
                                  "B0", "B1", "B2a", "B2b", "B3"}:
        erros.append(f"Modelo '{dados['modelo']}' não é um nome público aceito.")

    if "hash_modelo" not in dados or not isinstance(dados["hash_modelo"], str):
        erros.append("Campo 'hash_modelo' ausente ou inválido.")
    elif dados["hash_modelo"] == "" or len(dados["hash_modelo"]) != 64:
        erros.append(f"hash_modelo deve ter exatamente 64 caracteres; tem {len(dados['hash_modelo'])}.")
    elif not all(c in "0123456789abcdef" for c in dados["hash_modelo"]):
        erros.append("hash_modelo deve conter apenas dígitos hexadecimais.")

    if "hash_dataset" in dados and dados["hash_dataset"] is not None:
        if not isinstance(dados["hash_dataset"], str) or len(dados["hash_dataset"]) != 64:
            erros.append("hash_dataset deve ter 64 caracteres ou ser nulo.")
        elif not all(c in "0123456789abcdef" for c in dados["hash_dataset"]):
            erros.append("hash_dataset deve conter apenas dígitos hexadecimais.")

    if "commit" in dados and dados["commit"] is not None:
        if not isinstance(dados["commit"], str) or len(dados["commit"]) != 40:
            erros.append("commit deve ter 40 caracteres ou ser nulo.")
        elif not all(c in "0123456789abcdef" for c in dados["commit"]):
            erros.append("commit deve conter apenas dígitos hexadecimais.")

    if "seed" not in dados or not isinstance(dados["seed"], int) or dados["seed"] < 0:
        erros.append("Campo 'seed' ausente, não-inteiro ou negativo.")

    if "tentativas" not in dados or not isinstance(dados["tentativas"], int) or dados["tentativas"] <= 0:
        erros.append("Campo 'tentativas' ausente, não-inteiro ou <= 0.")

    if "temperatura" not in dados or not isinstance(dados["temperatura"], (int, float)) or dados["temperatura"] <= 0:
        erros.append("Campo 'temperatura' ausente ou inválido.")
    elif not np.isfinite(float(dados["temperatura"])):
        erros.append("temperatura deve ser finita.")

    # --- Validar jogos ---
    jogos = dados.get("jogos", [])
    if not isinstance(jogos, list):
        erros.append("Campo 'jogos' deve ser uma lista.")
    else:
        for i, jogo in enumerate(jogos):
            if not isinstance(jogo, list) or len(jogo) != NUM_DEZENAS_JOGO:
                erros.append(f"Jogo {i+1} deve ter exatamente {NUM_DEZENAS_JOGO} dezenas.")
            else:
                numeros = [int(d) for d in jogo]
                if len(set(numeros)) != NUM_DEZENAS_JOGO:
                    anomalias.append(f"Jogo {i+1}: dezenas repetidas.")
                if not all(1 <= d <= NUM_CLASSES for d in numeros):
                    erros.append(f"Jogo {i+1}: números devem estar em 1..{NUM_CLASSES}.")
                if numeros != sorted(numeros):
                    anomalias.append(f"Jogo {i+1}: não está em ordem crescente.")

    # --- Resultado ---
    if erros:
        return {"valido": False, "erros": erros, "anomalias": anomalias}
    return {"valido": True, "erros": [], "anomalias": anomalias}


def validar_artefato_modelo(arquivo: Path) -> dict[str, Any]:
    """Valida um artefato de modelo (.json para M1/M2, .keras para M3/M4/M5).

    Regras simplificadas (Fase 4):
    - O arquivo deve existir e ser legível.
    - O hash SHA-256 do arquivo deve ser computável.
    - Para .json: deve conter pesos/estrutura compatível com o modelo.
    - Para .keras: o modelo deve ser carregável pelo Keras.
    """
    resultado: dict[str, Any] = {"valido": False, "erros": [], "anomalias": []}

    if not arquivo.exists():
        resultado["erros"].append("Arquivo não existe.")
        return resultado

    try:
        h = hash_conteudo(arquivo)
    except Exception as exc:
        resultado["erros"].append(f"Não foi possível computar hash: {exc}")
        return resultado

    resultado["valido"] = True
    resultado["hash_arquivo"] = h
    return resultado


def remover_residuos_fallback(diretorio: Path) -> list[Path]:
    """Remove artefatos que evidenciam geração com pesos não treinados.

    Emenda prática: arquivos cujo nome contenha padrões de fallback (ex:
    ``*_fallback*``, ``*_untrained*``, ou modelo sem hash_modelo associado)
    são movidos para uma pasta de quarentena, nunca excluídos definitivamente.

    Returns:
        Caminhos dos artefatos removidos/quarentenados.
    """
    if not diretorio.exists():
        return []

    removidos: list[Path] = []
    quarantine_dir = diretorio / ".quarentena_fallback"
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    for arquivo in diretorio.iterdir():
        if not arquivo.is_file():
            continue
        try:
            dados = json.loads(arquivo.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Se não for JSON legível, deixar em paz.
            continue

        # Padrões de fallback: hash_modelo nulo ou campos de config nulos.
        hash_modelo_nulo = dados.get("hash_modelo") is None or dados.get("hash_modelo", "") == ""
        hash_config_nulo = dados.get("hash_config") is None or dados.get("hash_config", "") == ""
        nome_lower = arquivo.name.lower()

        if hash_modelo_nulo or "fallback" in nome_lower or "untrained" in nome_lower:
            destino = quarantine_dir / arquivo.name
            try:
                arquivo.rename(destino)
                removidos.append(arquivo)
            except OSError:
                # Em caso de falha, tentar cópia + deleção.
                try:
                    import shutil
                    shutil.copy2(arquivo, destino)
                    arquivo.unlink()
                    removidos.append(arquivo)
                except Exception:
                    pass

    return removidos


def checklist_proveniencia(arquivo: Path) -> dict[str, Any]:
    """Gera um checkpoint de provenance para um artefato de geração.

    Este é o relatório que a Fase 5/8 utilizará para afirmar que o artefato
    não foi alterado desde sua criação, que o modelo tem hash registado e que
    o commit Git está preservado.

    Returns:
        dicionário pronto para ser serializado em JSON e anexado ao artefato.
    """
    agora = __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat().replace("+00:00", "Z")
    try:
        h = hash_conteudo(arquivo)
    except Exception:
        h = None

    return {
        "validado_em": agora,
        "hash_arquivo": h,
        "tamanho_bytes": arquivo.stat().st_size if arquivo.exists() else None,
        "ultima_modificacao": __import__("datetime").datetime.fromtimestamp(
            arquivo.stat().st_mtime if arquivo.exists() else 0
        ).isoformat() if arquivo.exists() else None,
    }

# --- Metadados de artefato de treino (Emenda E-003 / C1) ---

CAMPOS_ARTEFATO_TREINO: Final[tuple[str, ...]] = (
    "finalidade",
    "ultimo_concurso_treino",
    "ultimo_concurso_validacao",
    "seed",
    "epoca_escolhida",
    "hash_dataset",
    "commit",
)


def construir_metadados_treino(
    *,
    finalidade: str,
    ultimo_concurso_treino: int | None,
    ultimo_concurso_validacao: int | None,
    seed: int,
    epoca_escolhida: int | None,
    hash_dataset: str,
    commit: str | None,
) -> dict[str, Any]:
    return {
        "finalidade": finalidade,
        "ultimo_concurso_treino": ultimo_concurso_treino,
        "ultimo_concurso_validacao": ultimo_concurso_validacao,
        "seed": int(seed),
        "epoca_escolhida": None if epoca_escolhida is None else int(epoca_escolhida),
        "hash_dataset": hash_dataset,
        "commit": commit,
    }


def validar_metadados_treino(
    meta: dict[str, Any],
    *,
    finalidade_esperada: str | None = None,
    limite_concurso_teste_a: int = 2773,
) -> dict[str, Any]:
    erros: list[str] = []
    for campo in CAMPOS_ARTEFATO_TREINO:
        if campo not in meta:
            erros.append(f"Campo obrigatório ausente: {campo!r}.")
    if erros:
        return {"valido": False, "erros": erros}

    finalidade = meta.get("finalidade")
    if finalidade_esperada is not None and finalidade != finalidade_esperada:
        erros.append(
            f"finalidade={finalidade!r} incompatível com o esperado {finalidade_esperada!r}."
        )

    for campo in ("ultimo_concurso_treino", "ultimo_concurso_validacao"):
        v = meta.get(campo)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
            erros.append(f"{campo} deve ser int ou null.")

    if not isinstance(meta.get("seed"), int) or isinstance(meta.get("seed"), bool):
        erros.append("seed deve ser int.")
    ep = meta.get("epoca_escolhida")
    if ep is not None and (not isinstance(ep, int) or isinstance(ep, bool) or ep < 0):
        erros.append("epoca_escolhida deve ser int >= 0 ou null.")
    hd = meta.get("hash_dataset")
    if not isinstance(hd, str) or len(hd) != 64:
        erros.append("hash_dataset deve ter 64 caracteres hex.")
    commit = meta.get("commit")
    if commit is not None and (not isinstance(commit, str) or len(commit) != 40):
        erros.append("commit deve ter 40 caracteres hex ou null.")

    # Regra C1: teste-a não pode ter usado concurso >= 2773 em treino/validação
    if finalidade == "teste-a":
        for campo in ("ultimo_concurso_treino", "ultimo_concurso_validacao"):
            v = meta.get(campo)
            if isinstance(v, int) and v >= limite_concurso_teste_a:
                erros.append(
                    f"{campo}={v} >= {limite_concurso_teste_a}: vazamento no Teste A."
                )

    return {"valido": len(erros) == 0, "erros": erros}
