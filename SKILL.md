---
name: skill-octave-dsge
description: >
  Ativar quando o agente precisar executar modelos DSGE computacionalmente via
  GNU Octave + Dynare: rodar arquivos .mod, resolver estado estacionário, calcular
  IRFs, rodar estimação Bayesiana (MCMC), verificar Blanchard-Kahn, extrair
  decisão rules (P e Q), e exportar resultados para JSON. É a ponte entre o agente
  Python e o engine Dynare. Esta skill NÃO gera código .mod — use skill-geracao-dynare
  para isso. Também NÃO plota IRFs nem valida — apenas executa e extrai dados.
---
# Skill: Integração Octave + Dynare

## Propósito

Implementa o pipeline completo de execução computacional de modelos DSGE:
geração de script `.m` de execução → `subprocess` com Octave+Dynare →
captura de saída → parse de `.mat`/`.json` → formatação de resultados
para consumo pelo agente Python. Substitui MATLAB por GNU Octave (gratuito,
open-source) e utiliza Dynare como engine de resolução.

## O que esta skill NÃO faz

- Não gera código `.mod` (usar skill-geracao-dynare)
- Não plota IRFs ou gera gráficos (usar skill-irf-analise)
- Não valida modelos (usar skill-validacao-dsge)
- Não estima modelos por conta própria — chama o estimador do Dynare
- Não substitui a análise econômica — apenas executa computacionalmente

## Fontes

- Referência: `08-skill-octave-dsge.pdf` (especificação da skill)
- Documentação Dynare: https://www.dynare.org/documentation-and-support/
- Documentação GNU Octave: https://octave.org/doc/
- Documentação scipy.io.loadmat: https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.loadmat.html

---

## 1. config.py — Configuração Centralizada

Centraliza caminhos, timeouts e parâmetros de execução do Octave + Dynare.

```python
"""config.py — Configuração centralizada para execução Octave + Dynare."""
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DynareConfig:
    """Configuração para execução Octave + Dynare.

    Todos os caminhos e timeouts são centralizados aqui para evitar
    valores mágicos espalhados pelo código.
    """

    # ------------------------------------------------------------------
    # Caminhos
    # ------------------------------------------------------------------
    octave_bin: str = field(
        default_factory=lambda: os.environ.get(
            "OCTAVE_BIN", "/usr/bin/octave"
        )
    )
    """Caminho para o binário do GNU Octave."""

    dynare_path: str = field(
        default_factory=lambda: os.environ.get(
            "DYNARE_PATH", "/usr/local/lib/dynare/octave"
        )
    )
    """Caminho para a pasta do Dynare dentro do Octave."""

    workspace_dir: str = field(
        default_factory=lambda: os.path.join(
            os.getcwd(), "_dynare_workspace"
        )
    )
    """Diretório temporário para arquivos de execução."""

    json_exporter: str = field(
        default_factory=lambda: os.path.join(
            os.path.dirname(__file__), "json_exporter.m"
        )
    )
    """Caminho para o script Octave de exportação JSON."""

    # ------------------------------------------------------------------
    # Timeouts (segundos)
    # ------------------------------------------------------------------
    compile_timeout: int = 120
    """Timeout para compilação e resolução do modelo (2 min)."""

    estimation_timeout: int = 3600
    """Timeout para estimação Bayesiana/MCMC (1 hora)."""

    irf_timeout: int = 300
    """Timeout para cálculo de IRFs (5 min)."""

    # ------------------------------------------------------------------
    # Opções Dynare
    # ------------------------------------------------------------------
    noclear: bool = True
    """Manter workspace entre execuções."""

    nograph: bool = True
    """Suprimir gráficos (execução headless)."""

    nowarn: bool = True
    """Reduzir verbosidade de warnings."""

    pruning: bool = True
    """Usar pruning para modelos não-lineares."""

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    verbose: bool = False
    """Modo verboso para debugging."""

    log_file: Optional[str] = None
    """Arquivo de log (None = sem log)."""

    def __post_init__(self):
        """Garante que diretórios necessários existam."""
        os.makedirs(self.workspace_dir, exist_ok=True)
        if self.log_file:
            log_dir = os.path.dirname(self.log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)

    def get_timeout(self, mode: str) -> int:
        """Retorna o timeout apropriado para o modo de execução."""
        if mode == "estimate":
            return self.estimation_timeout
        elif mode == "irf":
            return self.irf_timeout
        else:
            return self.compile_timeout

    def build_dynare_options(self) -> list:
        """Constrói lista de opções para o comando dynare()."""
        opts = []
        if self.noclear:
            opts.append("noclear")
        if self.nograph:
            opts.append("nograph")
        if self.nowarn:
            opts.append("nowarn")
        if self.pruning:
            opts.append("pruning")
        return opts
```

---

## 2. exceptions.py — Hierarquia de Exceções

```python
"""exceptions.py — Exceções customizadas para execução Octave + Dynare."""
from typing import Optional


class DynareError(Exception):
    """Base para todas as exceções da skill octave-dsge."""
    pass


class DynareExecutionError(DynareError):
    """Octave/Dynare falhou na execução."""

    def __init__(self, message: str,
                 return_code: Optional[int] = None,
                 stderr: Optional[str] = None):
        super().__init__(message)
        self.return_code = return_code
        self.stderr = stderr


class DynareCompilationError(DynareError):
    """Erro de sintaxe no arquivo .mod."""

    def __init__(self, message: str,
                 line_number: Optional[int] = None,
                 line_content: Optional[str] = None):
        super().__init__(message)
        self.line_number = line_number
        self.line_content = line_content


class DynareTimeoutError(DynareError):
    """Execução excedeu o timeout configurado."""

    def __init__(self, message: str,
                 timeout_seconds: Optional[int] = None):
        super().__init__(message)
        self.timeout_seconds = timeout_seconds


class MatParseError(DynareError):
    """Falha ao parsear arquivo .mat."""
    pass


class DynareNotInstalled(DynareError):
    """Octave ou Dynare não encontrado no sistema."""

    def __init__(self, component: str, path: Optional[str] = None):
        msg = f"{component} não encontrado"
        if path:
            msg += f" em {path}"
        super().__init__(msg)
        self.component = component
        self.path = path
```

---

## 3. mat_parser.py — Parse de Arquivos .mat

Lê arquivos `.mat` (binários MATLAB/Octave) usando `scipy.io.loadmat()`
e converte para dicionários Python tipados.

```python
"""mat_parser.py — Leitura de arquivos .mat para dicionários Python."""
import numpy as np
from scipy.io import loadmat
from typing import Any, Dict, List, Optional
from .exceptions import MatParseError


def parse_mat(mat_file: str,
              squeeze: bool = True,
              struct_as_record: bool = False) -> Dict[str, Any]:
    """
    Lê um arquivo .mat e retorna dicionário Python.

    Parâmetros
    ----------
    mat_file : str
        Caminho do arquivo .mat.
    squeeze : bool
        Remove dimensões unitárias dos arrays (padrão: True).
    struct_as_record : bool
        Converte structs MATLAB para dicts (padrão: False).

    Retorno
    -------
    dict com chaves: 'model', 'steady_state', 'irfs', 'eigenvalues',
                     'params', 'decision_rules', 'blanchard_kahn'.

    Exceções
    --------
    FileNotFoundError : se mat_file não existe.
    MatParseError : se arquivo está corrompido ou não é .mat válido.
    """
    import os
    if not os.path.exists(mat_file):
        raise FileNotFoundError(f"Arquivo .mat não encontrado: {mat_file}")

    try:
        # 1. Carregar com scipy
        raw = loadmat(mat_file, squeeze_me=squeeze,
                      struct_as_record=struct_as_record)
    except Exception as e:
        raise MatParseError(
            f"Falha ao ler arquivo .mat: {e}"
        ) from e

    # 2. Filtrar metadados do MATLAB (chaves começam com __)
    data = {k: v for k, v in raw.items() if not k.startswith('__')}

    # 3. Converter numpy types → Python types
    result = {}
    for key, value in data.items():
        try:
            result[key] = _convert_numpy(value)
        except Exception as e:
            result[key] = str(e)

    # 4. Extrair componentes conhecidos do Dynare
    parsed = {
        'model': _extract_model_info(result),
        'steady_state': _extract_steady_state(result),
        'eigenvalues': _extract_eigenvalues(result),
        'irfs': _extract_irfs(result),
        'params': _extract_params(result),
        'decision_rules': _extract_dr(result),
        'blanchard_kahn': _extract_bk(result),
        'raw': result
    }

    return parsed


def _convert_numpy(value: Any) -> Any:
    """
    Converte tipos numpy para tipos Python padrão recursivamente.

    Tabela de conversão:
      numpy.ndarray  → list (1D) ou list of lists (2D)
      numpy.float64  → float
      numpy.int64    → int
      numpy.bool_    → bool
      numpy.str_     → str
      numpy.complex128 → complex
      numpy.void (struct) → dict
    """
    if isinstance(value, np.ndarray):
        # Array com elementos complexos
        if value.dtype.kind == 'c':
            return [_convert_numpy(v) for v in value.flatten()]

        # Array de structs (MATLAB struct array)
        if value.dtype.kind == 'V' and value.dtype.names is not None:
            return {
                name: _convert_numpy(value[name].flatten()[0]
                                     if value[name].size == 1
                                     else value[name])
                for name in value.dtype.names
            }

        # Array numérico
        if value.size == 0:
            return []
        if value.size == 1 and len(value.shape) == 0:
            return _convert_numpy(value.item())

        # Matriz 2D
        if len(value.shape) == 2:
            return value.tolist()
        # Array 1D
        return value.tolist()

    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.str_, bytes)):
        if isinstance(value, bytes):
            return value.decode('utf-8', errors='replace')
        return str(value)
    if isinstance(value, np.complexfloating):
        return complex(value)
    if isinstance(value, np.void):
        # MATLAB struct armazenado como numpy.void
        if value.dtype.names is not None:
            return {
                name: _convert_numpy(value[name])
                for name in value.dtype.names
            }
        return str(value)

    # Tipos Python padrão: retornar como estão
    if isinstance(value, (int, float, bool, str, complex)):
        return value
    if isinstance(value, list):
        return [_convert_numpy(v) for v in value]
    if isinstance(value, dict):
        return {k: _convert_numpy(v) for k, v in value.items()}

    return value


def _extract_model_info(data: Dict) -> Dict:
    """Extrai informações do modelo (nomes, tamanhos)."""
    model = {}
    for prefix in ['M_', 'M']:
        m = data.get(prefix, {})
        if isinstance(m, dict):
            model['endo_names'] = _convert_numpy(m.get('endo_names', []))
            model['exo_names'] = _convert_numpy(m.get('exo_names', []))
            model['param_names'] = _convert_numpy(m.get('param_names', []))
            model['n_endo'] = _convert_numpy(m.get('endo_nbr', 0))
            model['n_exo'] = _convert_numpy(m.get('exo_nbr', 0))
            model['n_params'] = _convert_numpy(m.get('param_nbr', 0))
            model['params'] = _convert_numpy(m.get('params', []))
            model['fname'] = _convert_numpy(m.get('fname', ''))
            break
    return model


def _extract_steady_state(data: Dict) -> Optional[Dict]:
    """Extrai estado estacionário."""
    for prefix in ['oo_', 'oo']:
        oo = data.get(prefix, {})
        if isinstance(oo, dict):
            ss = oo.get('steady_state', oo.get('steady_state', None))
            if ss is not None:
                return {
                    'values': _convert_numpy(ss),
                    'names': data.get('M_', data.get('M', {})).get(
                        'endo_names', []
                    )
                }
    return None


def _extract_eigenvalues(data: Dict) -> Optional[List]:
    """Extrai autovalores da solução."""
    for prefix in ['oo_', 'oo']:
        oo = data.get(prefix, {})
        if isinstance(oo, dict):
            dr = oo.get('dr', None)
            if isinstance(dr, dict):
                eigval = dr.get('eigval', None)
                if eigval is not None:
                    return _convert_numpy(eigval)
    return None


def _extract_irfs(data: Dict) -> Optional[Dict]:
    """Extrai IRFs."""
    for prefix in ['oo_', 'oo']:
        oo = data.get(prefix, {})
        if isinstance(oo, dict):
            irfs = oo.get('irfs', None)
            if irfs is not None:
                return _convert_numpy(irfs)
    return None


def _extract_params(data: Dict) -> Optional[Dict]:
    """Extrai parâmetros."""
    m = data.get('M_', data.get('M', {}))
    if isinstance(m, dict):
        names = m.get('param_names', [])
        vals = m.get('params', [])
        if names and vals is not None:
            names_list = _convert_numpy(names)
            vals_list = _convert_numpy(vals)
            if isinstance(names_list, list) and isinstance(vals_list, list):
                return dict(zip(names_list, vals_list))
    return None


def _extract_dr(data: Dict) -> Optional[Dict]:
    """Extrai decision rules (matrizes P e Q da solução)."""
    for prefix in ['oo_', 'oo']:
        oo = data.get(prefix, {})
        if isinstance(oo, dict):
            dr = oo.get('dr', None)
            if isinstance(dr, dict):
                ghx = dr.get('ghx', None)   # P
                ghu = dr.get('ghu', None)   # Q (impacto dos choques)
                if ghx is not None or ghu is not None:
                    return {
                        'ghx': _convert_numpy(ghx) if ghx is not None else None,
                        'ghu': _convert_numpy(ghu) if ghu is not None else None,
                        'kstate': dr.get('kstate', None),
                        'order': _convert_numpy(dr.get('order', 1))
                    }
    return None


def _extract_bk(data: Dict) -> Optional[Dict]:
    """Extrai informações de Blanchard-Kahn."""
    eigenvalues = _extract_eigenvalues(data)
    if eigenvalues is not None:
        modulos = [abs(complex(e)) if not isinstance(e, (int, float))
                   else abs(e) for e in eigenvalues]
        n_inst = sum(1 for m in modulos if m > 1.0 + 1e-6)
        # Tentar obter n_forward de M_
        dr = data.get('oo_', data.get('oo', {})).get('dr', {})
        n_forward = 0
        if isinstance(dr, dict):
            n_forward = len(_convert_numpy(
                dr.get('inv_order_var', [])
            )) if dr.get('inv_order_var') is not None else 0

        return {
            'eigenvalues': eigenvalues,
            'modulos': modulos,
            'n_instaveis': n_inst,
            'n_forward': n_forward,
            'satisfeito': n_inst == n_forward
        }
    return None
```

---

## 4. json_exporter.m — Script Octave de Exportação JSON

Script que roda dentro do processo Octave após a execução do Dynare.
Acessa as variáveis do workspace (`oo_`, `M_`, `options_`) e exporta
tudo para JSON usando a biblioteca `jsonlab`.

```matlab
% json_exporter.m
% Exporta resultados Dynare para JSON.
% Chamado APÓS dynare rodar o .mod.
% Requer: oo_, M_, options_ no workspace.
%
% Uso no Octave:
%   json_exporter('dynare_results.json');
%
% Se jsonlab não estiver instalado, faz auto-instalação.

function json_exporter(output_file)
  if nargin < 1
    output_file = 'dynare_results.json';
  end

  % ------------------------------------------------------------------
  % Auto-instalação de jsonlab (se necessário)
  % ------------------------------------------------------------------
  if ~exist('savejson', 'file')
    fprintf('json_exporter: Instalando jsonlab...\n');
    try
      pkg install -forge io;
      pkg install -forge jsonlab;
    catch err
      fprintf('json_exporter: ERRO ao instalar jsonlab: %s\n', err.message);
      fprintf('json_exporter: Usando fallback manual para JSON.\n');
    end
  end

  % Carregar jsonlab (se disponível)
  try
    pkg load jsonlab;
    has_jsonlab = true;
  catch
    has_jsonlab = false;
  end

  % ------------------------------------------------------------------
  % Montar estrutura de resultados
  % ------------------------------------------------------------------
  result = struct();

  % 1. Metadados do modelo
  try
    result.model.name = M_.fname;
    result.model.endo_names = M_.endo_names;
    result.model.exo_names = M_.exo_names;
    result.model.param_names = M_.param_names;
    result.model.endo_nbr = M_.endo_nbr;
    result.model.exo_nbr = M_.exo_nbr;
    result.model.param_nbr = M_.param_nbr;
    result.model.params = M_.params;
  catch
    fprintf('json_exporter: AVISO: M_ não disponível.\n');
  end

  % 2. Estado estacionário
  try
    if isfield(oo_, 'steady_state')
      result.steady_state.values = oo_.steady_state;
      result.steady_state.names = M_.endo_names;
    end
  catch
    fprintf('json_exporter: AVISO: steady_state não disponível.\n');
  end

  % 3. Autovalores e Blanchard-Kahn
  try
    if isfield(oo_, 'dr') && isfield(oo_.dr, 'eigval')
      result.eigenvalues = oo_.dr.eigval;
      result.blanchard_kahn = struct();
      eigval = oo_.dr.eigval(:);
      result.blanchard_kahn.n_instaveis = sum(abs(eigval) > 1.000001);
      if isfield(oo_.dr, 'inv_order_var')
        result.blanchard_kahn.n_forward = length(oo_.dr.inv_order_var);
      else
        result.blanchard_kahn.n_forward = 0;
      end
      result.blanchard_kahn.satisfeito = ...
        (result.blanchard_kahn.n_instaveis == result.blanchard_kahn.n_forward);
    end
  catch
    fprintf('json_exporter: AVISO: autovalores não disponíveis.\n');
  end

  % 4. Decision rules (ghx = P, ghu = Q)
  try
    if isfield(oo_, 'dr')
      if isfield(oo_.dr, 'ghx')
        result.decision_rules.ghx = oo_.dr.ghx;
      end
      if isfield(oo_.dr, 'ghu')
        result.decision_rules.ghu = oo_.dr.ghu;
      end
      if isfield(oo_.dr, 'kstate')
        result.decision_rules.kstate = oo_.dr.kstate;
      end
      if isfield(oo_.dr, 'order')
        result.decision_rules.order = oo_.dr.order;
      end
    end
  catch
    fprintf('json_exporter: AVISO: decision rules não disponíveis.\n');
  end

  % 5. IRFs
  try
    if isfield(oo_, 'irfs')
      irf_struct = struct();
      fnames = fieldnames(oo_.irfs);
      for i = 1:length(fnames)
        irf_struct.(fnames{i}) = oo_.irfs.(fnames{i});
      end
      result.irfs = irf_struct;
    end
  catch
    fprintf('json_exporter: AVISO: IRFs não disponíveis.\n');
  end

  % 6. Resultados de estimação
  try
    if isfield(oo_, 'posterior_mode')
      result.estimation.posterior_mode = oo_.posterior_mode;
    end
    if isfield(oo_, 'posterior_mean')
      result.estimation.posterior_mean = oo_.posterior_mean;
    end
    if isfield(oo_, 'posterior_std')
      result.estimation.posterior_std = oo_.posterior_std;
    end
    if isfield(oo_, 'posterior_hpd')
      int_struct = struct();
      hpd_names = fieldnames(oo_.posterior_hpd);
      for i = 1:length(hpd_names)
        int_struct.(hpd_names{i}) = oo_.posterior_hpd.(hpd_names{i});
      end
      result.estimation.hpd_intervals = int_struct;
    end
  catch
    fprintf('json_exporter: AVISO: resultados de estimação não disponíveis.\n');
  end

  % 7. Decomposições
  try
    if isfield(oo_, 'variance_decomposition')
      result.variance_decomposition = oo_.variance_decomposition;
    end
  catch
    fprintf('json_exporter: AVISO: variance_decomposition não disponível.\n');
  end

  try
    if isfield(oo_, 'conditional_variance_decomposition')
      result.conditional_var_decomp = oo_.conditional_variance_decomposition;
    end
  catch
    fprintf('json_exporter: AVISO: conditional_var_decomp não disponível.\n');
  end

  % 8. Opções utilizadas
  try
    result.options.order = options_.order;
    result.options.pruning = options_.pruning;
    result.options.periods = options_.periods;
  catch
    fprintf('json_exporter: AVISO: options_ não disponível.\n');
  end

  % ------------------------------------------------------------------
  % Exportar para JSON
  % ------------------------------------------------------------------
  if has_jsonlab
    % Usar savejson do jsonlab
    json_str = savejson('', result, 'Compact', true);
  else
    % Fallback: JSON manual simplificado
    json_str = manual_json(result);
  end

  fid = fopen(output_file, 'w');
  if fid == -1
    fprintf('json_exporter: ERRO: não foi possível abrir %s para escrita.\n', ...
            output_file);
    return;
  end
  fprintf(fid, '%s', json_str);
  fclose(fid);
  fprintf('json_exporter: Resultados exportados para %s\n', output_file);
end


% ---------------------------------------------------------------------
% Função fallback para JSON manual (sem jsonlab)
% ---------------------------------------------------------------------
function str = manual_json(data)
  % Converte struct MATLAB para JSON simplificado.
  % Não cobre todos os casos, mas é suficiente para dados numéricos.
  if isstruct(data)
    fields = fieldnames(data);
    parts = {};
    for i = 1:length(fields)
      key = fields{i};
      val = manual_json(data.(key));
      parts{end+1} = sprintf('"%s": %s', key, val);
    end
    str = ['{' strjoin(parts, ', ') '}'];
  elseif isnumeric(data)
    if isscalar(data)
      if isreal(data)
        str = sprintf('%.15g', data);
      else
        str = sprintf('{"real": %.15g, "imag": %.15g}', real(data), imag(data));
      end
    else
      % Matriz: converter para lista de listas
      [rows, cols] = size(data);
      if rows == 1 || cols == 1
        % Vetor
        elems = arrayfun(@(x) manual_json(x), data, 'UniformOutput', false);
        str = ['[' strjoin(elems, ', ') ']'];
      else
        % Matriz 2D
        row_strs = {};
        for r = 1:rows
          elems = arrayfun(@(x) manual_json(x), data(r, :), ...
                          'UniformOutput', false);
          row_strs{end+1} = ['[' strjoin(elems, ', ') ']'];
        end
        str = ['[' strjoin(row_strs, ', ') ']'];
      end
    end
  elseif ischar(data)
    str = sprintf('"%s"', data);
  elseif iscell(data)
    elems = cellfun(@manual_json, data, 'UniformOutput', false);
    str = ['[' strjoin(elems, ', ') ']'];
  elseif islogical(data)
    if isscalar(data)
      str = bool2str(data);
    else
      elems = arrayfun(@(x) bool2str(x), data, 'UniformOutput', false);
      str = ['[' strjoin(elems, ', ') ']'];
    end
  elseif isempty(data)
    str = 'null';
  else
    str = sprintf('"%s"', class(data));
  end
end

function s = bool2str(b)
  if b
    s = 'true';
  else
    s = 'false';
  end
end

function s = strjoin(parts, delim)
  s = '';
  for i = 1:length(parts)
    if i > 1
      s = [s delim];
    end
    s = [s parts{i}];
  end
end
```

---

## 5. octave_runner.py — Motor de Execução Octave + Dynare

Módulo central da skill. Executa arquivos `.mod` via Octave+Dynare usando
`subprocess`, captura saída, trata erros e retorna resultados estruturados.

```python
"""octave_runner.py — Execução de modelos DSGE via Octave + Dynare."""
import os
import subprocess
import time
import re
import shutil
import tempfile
from typing import Optional, List
from dataclasses import dataclass, field
from .config import DynareConfig
from .exceptions import (
    DynareExecutionError,
    DynareCompilationError,
    DynareTimeoutError,
    DynareNotInstalled,
    MatParseError,
)
from .mat_parser import parse_mat


@dataclass
class DynareResult:
    """Resultado completo da execução Dynare.

    Attributes
    ----------
    success : bool
        Execução bem-sucedida?
    mod_file : str
        Caminho do arquivo .mod executado.
    mat_file : str or None
        Caminho do arquivo .mat gerado (se houver).
    json_file : str or None
        Caminho do arquivo .json exportado (se houver).
    stdout : str
        Saída padrão do Octave.
    stderr : str
        Saída de erro do Octave.
    return_code : int
        Código de retorno do processo.
    elapsed_seconds : float
        Tempo de execução.
    warnings : list of str
        Avisos extraídos da saída.
    dynare_version : str or None
        Versão do Dynare detectada.
    data : dict or None
        Dados parseados (disponível apenas se success=True).
    error_message : str or None
        Mensagem de erro amigável.
    """
    success: bool
    mod_file: str
    mat_file: Optional[str] = None
    json_file: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    return_code: int = -1
    elapsed_seconds: float = 0.0
    warnings: list = field(default_factory=list)
    dynare_version: Optional[str] = None
    data: Optional[dict] = None
    error_message: Optional[str] = None


# ------------------------------------------------------------------
# Função principal
# ------------------------------------------------------------------
def run_model(mod_file: str,
              config: Optional[DynareConfig] = None,
              mode: str = "full",
              ) -> DynareResult:
    """
    Executa um modelo .mod via Octave + Dynare.

    Parâmetros
    ----------
    mod_file : str
        Caminho para o arquivo .mod.
    config : DynareConfig, opcional
        Configuração (usa padrão se None).
    mode : str
        Modo de execução:
        - 'compile'  : apenas compilar e resolver steady state
        - 'estimate' : rodar estimação Bayesiana (MCMC)
        - 'irf'      : calcular IRFs
        - 'full'     : tudo (compilar + estimar + IRFs)

    Retorno
    -------
    DynareResult com status, logs, dados e erros.

    Exceções
    --------
    DynareNotInstalled : Octave ou Dynare não encontrado.
    DynareCompilationError : erro de sintaxe no .mod.
    DynareTimeoutError : execução excedeu timeout.
    DynareExecutionError : falha geral na execução.
    """
    if config is None:
        config = DynareConfig()

    start_time = time.time()

    # ------------------------------------------------------------------
    # 1. VALIDAR ENTRADA
    # ------------------------------------------------------------------
    # Verificar se .mod existe
    if not os.path.isfile(mod_file):
        raise FileNotFoundError(f"Arquivo .mod não encontrado: {mod_file}")

    # Verificar se Octave existe
    if not os.path.isfile(config.octave_bin):
        raise DynareNotInstalled(
            component="GNU Octave",
            path=config.octave_bin
        )

    # Verificar se Dynare existe (pelo menos o diretório)
    if not os.path.isdir(config.dynare_path):
        # Não levantar exceção — pode estar em path diferente
        # A verificação será feita na execução
        pass

    # ------------------------------------------------------------------
    # 2. PREPARAR WORKSPACE
    # ------------------------------------------------------------------
    workspace = config.workspace_dir
    os.makedirs(workspace, exist_ok=True)

    # Copiar .mod para o workspace (com nome base)
    mod_basename = os.path.basename(mod_file)
    mod_name = os.path.splitext(mod_basename)[0]
    dest_mod = os.path.join(workspace, mod_basename)
    shutil.copy2(mod_file, dest_mod)

    # ------------------------------------------------------------------
    # 3. MONTAR COMANDO OCTAVE
    # ------------------------------------------------------------------
    timeout = config.get_timeout(mode)
    dynare_opts = ' '.join(config.build_dynare_options())
    json_output = os.path.join(workspace, f"{mod_name}_results.json")

    # Script de execução
    script_lines = [
        "%% Script gerado pela skill-octave-dsge",
        f"addpath('{config.dynare_path}');",
        "",
        "%% Executar Dynare",
        "try",
        f"  dynare {mod_name} {dynare_opts};",
        "catch err",
        '  fprintf("ERRO_DYNARE: %s\\n", err.message);',
        "  exit(1);",
        "end_try_catch",
        "",
        "%% Verificar se Dynare completou",
        'if ~exist("oo_", "var")',
        '  fprintf("ERRO_DYNARE: Dynare não completou a execução.\\n");',
        "  exit(1);",
        "end",
        "",
        "%% Exportar resultados para JSON",
    ]

    # Adicionar json_exporter ao script
    # Se json_exporter.m existe, copiar para workspace e chamar
    json_exporter_path = config.json_exporter
    if os.path.isfile(json_exporter_path):
        dest_json_exporter = os.path.join(workspace, "json_exporter.m")
        shutil.copy2(json_exporter_path, dest_json_exporter)
        script_lines.extend([
            "try",
            f"  json_exporter('{json_output}');",
            "catch err",
            '  fprintf("AVISO_JSON: %s\\n", err.message);',
            "end_try_catch",
        ])
    else:
        # json_exporter embutido inline
        script_lines.extend([
            "%% Fallback: exportação manual de resultados principais",
            "try",
            '  fid = fopen(\'dynare_stdout.txt\', \'w\');',
            '  fprintf(fid, "Dynare executado com sucesso.\\n");',
            '  fprintf(fid, "Use mat_parser.py para ler .mat\\n");',
            '  fclose(fid);',
            "catch",
            "end_try_catch",
        ])

    script_lines.extend([
        "",
        "%% Finalizar",
        'fprintf("DYNARE_OK: Execução concluída.\\n");',
        "exit(0);",
    ])

    script_content = "\n".join(script_lines)

    # Salvar script de execução no workspace
    run_script = os.path.join(workspace, "_run_script.m")
    with open(run_script, 'w', encoding='utf-8') as f:
        f.write(script_content)

    # ------------------------------------------------------------------
    # 4. EXECUTAR SUBPROCESS
    # ------------------------------------------------------------------
    if config.verbose:
        print(f"[octave_runner] Executando: {config.octave_bin} "
              f"--no-gui --no-window-system {run_script}")
        print(f"[octave_runner] Workspace: {workspace}")
        print(f"[octave_runner] Timeout: {timeout}s")

    try:
        proc = subprocess.run(
            [
                config.octave_bin,
                "--no-gui",
                "--no-window-system",
                "--norc",
                run_script
            ],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout
        )
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        raise DynareTimeoutError(
            f"Execução excedeu timeout de {timeout}s para "
            f"modo '{mode}'.",
            timeout_seconds=timeout
        )

    elapsed = time.time() - start_time
    stdout = proc.stdout
    stderr = proc.stderr
    return_code = proc.returncode

    # ------------------------------------------------------------------
    # 5. EXTRAIR WARNINGS E VERSÃO
    # ------------------------------------------------------------------
    warnings = _extract_warnings(stdout, stderr)
    dynare_version = _detect_dynare_version(stdout)

    # ------------------------------------------------------------------
    # 6. VERIFICAR SUCESSO
    # ------------------------------------------------------------------
    success = True
    error_message = None

    # Critérios de sucesso
    if return_code != 0:
        success = False
        error_message = (
            f"Octave retornou código {return_code}. "
            f"Verificar stderr para detalhes."
        )

    # Verificar "error" no stdout (Dynare pode reportar erro sem exit code != 0)
    if success and _has_dynare_error(stdout):
        success = False
        error_message = _extract_dynare_error(stdout)

    # Verificar se .mat foi gerado (para modos que geram .mat)
    mat_file = _find_mat_file(workspace, mod_name)
    if success and mode in ("compile", "estimate", "full") and mat_file is None:
        # Apenas warning — alguns modos podem não gerar .mat
        warnings.append("Arquivo .mat não encontrado no workspace.")

    # ------------------------------------------------------------------
    # 7. PARSEAR RESULTADOS
    # ------------------------------------------------------------------
    data = None
    if success:
        # Tentar ler JSON primeiro
        if os.path.isfile(json_output):
            try:
                import json
                with open(json_output, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if config.verbose:
                    print(f"[octave_runner] JSON carregado: {json_output}")
            except Exception as e:
                warnings.append(f"Falha ao ler JSON: {e}. Tentando .mat.")

        # Fallback: parsear .mat
        if data is None and mat_file and os.path.isfile(mat_file):
            try:
                data = parse_mat(mat_file)
                if config.verbose:
                    print(f"[octave_runner] .mat parseado: {mat_file}")
            except (MatParseError, Exception) as e:
                warnings.append(f"Falha ao parsear .mat: {e}")

    # ------------------------------------------------------------------
    # 8. LIMPEZA (opcional)
    # ------------------------------------------------------------------
    # Manter workspace para debugging se verbose
    if not config.verbose:
        # Remover script de execução (manter .mod e resultados)
        for f in [run_script, dest_mod]:
            if os.path.isfile(f):
                try:
                    os.remove(f)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # 9. MONTAR RESULTADO
    # ------------------------------------------------------------------
    return DynareResult(
        success=success,
        mod_file=mod_file,
        mat_file=mat_file,
        json_file=json_output if os.path.isfile(json_output) else None,
        stdout=stdout,
        stderr=stderr,
        return_code=return_code,
        elapsed_seconds=elapsed,
        warnings=warnings,
        dynare_version=dynare_version,
        data=data,
        error_message=error_message
    )


# ------------------------------------------------------------------
# Funções auxiliares
# ------------------------------------------------------------------
def _extract_warnings(stdout: str, stderr: str) -> List[str]:
    """Extrai warnings relevantes da saída do Octave/Dynare."""
    warnings = []

    # Procurar por warnings no stdout
    for line in stdout.split('\n'):
        if 'warning' in line.lower() or 'Warning' in line:
            warnings.append(line.strip())
        if 'AVISO_' in line:
            warnings.append(line.strip())

    # Procurar por warnings no stderr
    for line in stderr.split('\n'):
        line = line.strip()
        if line and 'warning' in line.lower():
            warnings.append(line)

    # Limitar número de warnings
    return warnings[:20]


def _detect_dynare_version(stdout: str) -> Optional[str]:
    """Tenta detectar a versão do Dynare na saída."""
    match = re.search(r'Dynare\s+version:\s*(\S+)', stdout, re.IGNORECASE)
    if match:
        return match.group(1)

    match = re.search(r'Dynare (\d+\.\d+)', stdout)
    if match:
        return match.group(1)

    return None


def _has_dynare_error(stdout: str) -> bool:
    """Verifica se o Dynare reportou erro no stdout."""
    error_patterns = [
        'error:', 'Error:', 'ERRO_DYNARE',
        'ERROR', '??? Error',
        'dynare: error',
        'Blanchard Kahn conditions',
    ]
    for pattern in error_patterns:
        for line in stdout.split('\n'):
            if pattern in line:
                return True
    return False


def _extract_dynare_error(stdout: str) -> Optional[str]:
    """Extrai a mensagem de erro principal do Dynare."""
    lines = stdout.split('\n')
    for i, line in enumerate(lines):
        if 'error:' in line.lower() or 'ERRO_DYNARE' in line:
            # Capturar a linha e a próxima (contexto)
            context = line.strip()
            if i + 1 < len(lines):
                context += ' | ' + lines[i + 1].strip()
            return context
    return "Erro não identificado na saída do Dynare."


def _find_mat_file(workspace: str, mod_name: str) -> Optional[str]:
    """
    Procura por arquivos .mat no workspace.

    O Dynare gera arquivos .mat com o nome do modelo.
    Pode gerar também com sufixos como _results.mat.
    """
    # Possíveis nomes
    candidates = [
        os.path.join(workspace, f"{mod_name}.mat"),
        os.path.join(workspace, f"{mod_name}_results.mat"),
    ]

    for path in candidates:
        if os.path.isfile(path):
            return path

    # Busca genérica por qualquer .mat no workspace
    import glob
    mat_files = glob.glob(os.path.join(workspace, "*.mat"))
    if mat_files:
        # Retornar o mais recente
        return max(mat_files, key=os.path.getmtime)

    return None
```

---

## 6. result_formatter.py — Formatação de Resultados

Transforma dados brutos (do .mat ou .json) em estruturas formatadas
que o agente Python pode consumir diretamente.

```python
"""result_formatter.py — Formatação de resultados Dynare para o agente."""
from typing import Any, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class FormattedResults:
    """Resultados formatados para consumo do agente.

    Attributes
    ----------
    summary : str
        Resumo em texto corrido (para o agente).
    steady_state : dict
        {nome_variavel: valor} do estado estacionário.
    eigenvalues : list of dict
        [{valor, modulo, estavel}] dos autovalores.
    irfs : dict
        {shock: {variavel: [valores_ao_longo_do_tempo]}}.
    params : dict
        {nome_parametro: valor}.
    blanchard_kahn : dict
        {satisfeito, n_instaveis, n_forward}.
    steady_state_table : str
        Tabela ASCII formatada.
    params_table : str
        Tabela ASCII formatada.
    eigenvalues_table : str
        Tabela ASCII formatada.
    warnings : list of str
        Avisos durante a formatação.
    errors : list of str
        Erros durante a formatação.
    bk_satisfied : bool
        Blanchard-Kahn satisfeito?
    """
    summary: str = ""
    steady_state: Dict[str, float] = None
    eigenvalues: List[Dict] = None
    irfs: Dict[str, Dict[str, List[float]]] = None
    params: Dict[str, float] = None
    blanchard_kahn: Dict = None
    steady_state_table: str = ""
    params_table: str = ""
    eigenvalues_table: str = ""
    warnings: List[str] = None
    errors: List[str] = None
    bk_satisfied: bool = False

    def __post_init__(self):
        if self.steady_state is None:
            self.steady_state = {}
        if self.eigenvalues is None:
            self.eigenvalues = []
        if self.irfs is None:
            self.irfs = {}
        if self.params is None:
            self.params = {}
        if self.blanchard_kahn is None:
            self.blanchard_kahn = {}
        if self.warnings is None:
            self.warnings = []
        if self.errors is None:
            self.errors = []


def format_steady_state(data: Dict[str, Any],
                        decimals: int = 6) -> Dict[str, float]:
    """
    Formata estado estacionário com nomes legíveis.

    Parâmetros
    ----------
    data : dict
        Dados provenientes de parse_mat() ou JSON.
    decimals : int
        Casas decimais para arredondamento.

    Retorno
    -------
    dict {nome_variavel: valor}
    """
    result = {}

    # Tentar do JSON primeiro
    ss = data.get('steady_state', data.get('steadyState', None))
    if ss is None:
        ss = data.get('steady_state', None)

    if ss is None:
        return {}

    values = ss.get('values', ss) if isinstance(ss, dict) else ss
    names = ss.get('names', []) if isinstance(ss, dict) else []

    if isinstance(values, list) and names:
        for nome, val in zip(names, values):
            try:
                result[str(nome)] = round(float(val), decimals)
            except (ValueError, TypeError):
                result[str(nome)] = val
    elif isinstance(values, dict):
        # Formato alternativo: {var: val}
        for k, v in values.items():
            try:
                result[str(k)] = round(float(v), decimals)
            except (ValueError, TypeError):
                result[str(k)] = v
    elif isinstance(values, (list, tuple)):
        # Apenas valores, sem nomes
        for i, v in enumerate(values):
            try:
                result[f"var_{i}"] = round(float(v), decimals)
            except (ValueError, TypeError):
                result[f"var_{i}"] = v

    return result


def _format_steady_state_table(ss: Dict[str, float]) -> str:
    """Gera tabela ASCII do estado estacionário."""
    if not ss:
        return "  (dados de estado estacionário não disponíveis)"

    linhas = []
    linhas.append("=" * 55)
    linhas.append("  ESTADO ESTACIONÁRIO")
    linhas.append("=" * 55)
    linhas.append(f"  {'Variável':<20} {'Valor':<15}")
    linhas.append("-" * 55)
    for nome, valor in ss.items():
        if isinstance(valor, (int, float)):
            linhas.append(f"  {nome:<20} {valor:<15.{6}f}")
        else:
            linhas.append(f"  {nome:<20} {str(valor):<15}")
    linhas.append("=" * 55)
    return "\n".join(linhas)


def format_irfs(data: Dict[str, Any],
                periods: int = 40,
                decimals: int = 4) -> Dict[str, Dict[str, List[float]]]:
    """
    Formata IRFs com períodos e nomes.

    Parâmetros
    ----------
    data : dict
    periods : int
        Número máximo de períodos a incluir.
    decimals : int
        Casas decimais.

    Retorno
    -------
    dict {shock: {variavel: [valores]}}
    """
    result = {}
    irfs_raw = data.get('irfs', None)

    if irfs_raw is None:
        return {}

    # Formato do Dynare: oo_.irfs.nome_var_nome_shock
    # Ex: irfs.y_e_A = [0.1, 0.05, ...]
    if isinstance(irfs_raw, dict):
        # Agrupar por shock
        shocks = set()
        for key in irfs_raw:
            # Tenta separar var_shock (ex: y_e_A)
            parts = key.rsplit('_', 1)
            if len(parts) == 2:
                var_name = parts[0]
                shock_name = parts[1]
            else:
                var_name = key
                shock_name = "default"

            shocks.add(shock_name)

        for shock in sorted(shocks):
            result[shock] = {}
            for key, values in irfs_raw.items():
                parts = key.rsplit('_', 1)
                if len(parts) == 2 and parts[1] == shock:
                    var_name = parts[0]
                elif shock == "default":
                    var_name = key
                else:
                    continue

                if isinstance(values, (list, tuple)):
                    vals = [round(float(v), decimals) for v in values[:periods]]
                elif hasattr(values, '__iter__'):
                    vals = [round(float(v), decimals) for v in list(values)[:periods]]
                else:
                    vals = [round(float(values), decimals)]

                result[shock][var_name] = vals

    return result


def format_eigenvalues(data: Dict[str, Any]) -> List[Dict]:
    """
    Formata autovalores com diagnóstico.

    Retorno
    -------
    list de dict: [{valor, real, imag, modulo, estavel}]
    """
    result = []

    eigenvalues = data.get('eigenvalues', None)
    if eigenvalues is None:
        return []

    if isinstance(eigenvalues, list):
        for i, ev in enumerate(eigenvalues):
            try:
                c = complex(ev)
                modulo = abs(c)
                result.append({
                    "indice": i,
                    "real": round(c.real, 6),
                    "imag": round(c.imag, 6),
                    "modulo": round(modulo, 6),
                    "estavel": modulo <= 1.0 + 1e-6
                })
            except (TypeError, ValueError):
                result.append({
                    "indice": i,
                    "real": float(ev) if isinstance(ev, (int, float)) else 0,
                    "imag": 0,
                    "modulo": float(abs(ev)) if isinstance(ev, (int, float)) else 0,
                    "estavel": False
                })

    return result


def _format_eigenvalues_table(eigenvalues: List[Dict]) -> str:
    """Gera tabela ASCII dos autovalores."""
    if not eigenvalues:
        return "  (autovalores não disponíveis)"

    linhas = []
    linhas.append("=" * 60)
    linhas.append("  AUTOVALORES")
    linhas.append("=" * 60)
    linhas.append(f"  {'#':<4} {'Real':<12} {'Imag':<12} {'Módulo':<12} {'Estável':<8}")
    linhas.append("-" * 60)
    n_inst = 0
    for ev in eigenvalues:
        estavel = ev.get('estavel', True)
        if not estavel:
            n_inst += 1
        status = "SIM" if estavel else "NÃO"
        linhas.append(
            f"  {ev['indice']:<4} {ev['real']:<12.6f} "
            f"{ev['imag']:<12.6f} {ev['modulo']:<12.6f} {status:<8}"
        )
    linhas.append("-" * 60)
    linhas.append(f"  Autovalores instáveis: {n_inst}")
    linhas.append("=" * 60)
    return "\n".join(linhas)


def format_estimation(data: Dict[str, Any],
                      decimals: int = 4) -> Dict[str, Any]:
    """
    Formata resultados de estimação Bayesiana.

    Retorno
    -------
    dict com 'posterior_mode', 'posterior_mean', 'posterior_std',
    'hpd_intervals' formatados.
    """
    result = {}
    est = data.get('estimation', data.get('posterior', None))

    if est is None:
        return {}

    for field in ['posterior_mode', 'posterior_mean', 'posterior_std']:
        vals = est.get(field, None)
        if isinstance(vals, dict):
            result[field] = {
                str(k): round(float(v), decimals)
                for k, v in vals.items()
            }
        elif isinstance(vals, (list, tuple)):
            result[field] = [round(float(v), decimals) for v in vals]

    hpd = est.get('hpd_intervals', est.get('posterior_hpd', None))
    if hpd is not None and isinstance(hpd, dict):
        result['hpd_intervals'] = {}
        for param, interval in hpd.items():
            if isinstance(interval, (list, tuple)) and len(interval) == 2:
                result['hpd_intervals'][str(param)] = {
                    'inferior': round(float(interval[0]), decimals),
                    'superior': round(float(interval[1]), decimals)
                }

    return result


def format_all(data: Dict[str, Any]) -> FormattedResults:
    """
    Formata todos os componentes de uma vez.

    Parâmetros
    ----------
    data : dict
        Dados provenientes de parse_mat() ou JSON.

    Retorno
    -------
    FormattedResults com todos os componentes.
    """
    warnings = []
    errors = []

    # Estado estacionário
    try:
        ss = format_steady_state(data)
    except Exception as e:
        ss = {}
        warnings.append(f"Erro ao formatar steady state: {e}")

    # Autovalores
    try:
        eigenvalues = format_eigenvalues(data)
    except Exception as e:
        eigenvalues = []
        warnings.append(f"Erro ao formatar autovalores: {e}")

    # IRFs
    try:
        irfs = format_irfs(data)
    except Exception as e:
        irfs = {}
        warnings.append(f"Erro ao formatar IRFs: {e}")

    # Parâmetros
    try:
        params = data.get('params', data.get('parameters', {}))
        if isinstance(params, dict):
            params = {str(k): float(v) if isinstance(v, (int, float)) else v
                      for k, v in params.items()}
        elif isinstance(params, list):
            # Tentar obter nomes
            model_info = data.get('model', {})
            param_names = model_info.get('param_names', [])
            if param_names and len(param_names) == len(params):
                params = dict(zip(param_names, params))
            else:
                params = {f"p{i}": float(v) if isinstance(v, (int, float)) else v
                          for i, v in enumerate(params)}
        else:
            params = {}
    except Exception as e:
        params = {}
        warnings.append(f"Erro ao extrair parâmetros: {e}")

    # Blanchard-Kahn
    try:
        bk = data.get('blanchard_kahn', data.get('blanchardKahn', {}))
        bk_satisfied = bk.get('satisfeito', bk.get('satisfied', False))
        if isinstance(bk_satisfied, (int, float)):
            bk_satisfied = bool(bk_satisfied)
    except Exception as e:
        bk = {}
        bk_satisfied = False
        warnings.append(f"Erro ao extrair BK: {e}")

    # Tabelas
    ss_table = _format_steady_state_table(ss)
    eig_table = _format_eigenvalues_table(eigenvalues)

    # Resumo textual
    n_inst = sum(1 for ev in eigenvalues if not ev.get('estavel', True))
    n_irfs = len(irfs)
    n_shocks = sum(len(vars) for vars in irfs.values())

    summary_parts = [
        f"Modelo executado via Dynare.",
        f"Estado estacionário: {len(ss)} variáveis.",
        f"Autovalores: {len(eigenvalues)} total, {n_inst} instáveis.",
        f"BK satisfeito: {'SIM' if bk_satisfied else 'NÃO'}.",
        f"IRFs: {n_irfs} choque(s), {n_shocks} séries.",
    ]
    summary = " ".join(summary_parts)

    return FormattedResults(
        summary=summary,
        steady_state=ss,
        eigenvalues=eigenvalues,
        irfs=irfs,
        params=params,
        blanchard_kahn=bk,
        steady_state_table=ss_table,
        params_table=_format_params_table(params),
        eigenvalues_table=eig_table,
        warnings=warnings,
        errors=errors,
        bk_satisfied=bk_satisfied
    )


def _format_params_table(params: Dict[str, float]) -> str:
    """Gera tabela ASCII dos parâmetros."""
    if not params:
        return "  (parâmetros não disponíveis)"

    linhas = []
    linhas.append("=" * 40)
    linhas.append("  PARÂMETROS")
    linhas.append("=" * 40)
    linhas.append(f"  {'Parâmetro':<20} {'Valor':<15}")
    linhas.append("-" * 40)
    for nome, valor in params.items():
        if isinstance(valor, (int, float)):
            linhas.append(f"  {nome:<20} {valor:<15.6f}")
        else:
            linhas.append(f"  {nome:<20} {str(valor):<15}")
    linhas.append("=" * 40)
    return "\n".join(linhas)
```

---

## 7. __init__.py — API Pública

```python
"""
skill-octave-dsge
=================
Execução de modelos DSGE via GNU Octave + Dynare.

Uso básico::

    from skill_octave_dsge import run_model
    from skill_octave_dsge.config import DynareConfig

    config = DynareConfig(verbose=True, estimation_timeout=7200)
    result = run_model(mod_file="meu_modelo.mod", config=config, mode="full")

    if result.success:
        print(result.data['steady_state'])
        print(result.data['blanchard_kahn'])
    else:
        print(result.error_message)
"""

from .octave_runner import run_model, DynareResult
from .mat_parser import parse_mat
from .result_formatter import (
    format_steady_state,
    format_irfs,
    format_eigenvalues,
    format_estimation,
    format_all,
    FormattedResults,
)
from .config import DynareConfig
from .exceptions import (
    DynareError,
    DynareExecutionError,
    DynareCompilationError,
    DynareTimeoutError,
    MatParseError,
    DynareNotInstalled,
)

__all__ = [
    # Principal
    'run_model',
    'DynareResult',
    # Parser
    'parse_mat',
    # Formatação
    'format_steady_state',
    'format_irfs',
    'format_eigenvalues',
    'format_estimation',
    'format_all',
    'FormattedResults',
    # Config
    'DynareConfig',
    # Exceções
    'DynareError',
    'DynareExecutionError',
    'DynareCompilationError',
    'DynareTimeoutError',
    'MatParseError',
    'DynareNotInstalled',
]

__version__ = '1.0.0'
```

---

## 8. Modos de Execução

| Modo | Descrição | Timeout padrão |
|---|---|---|
| `compile` | Compilar e resolver steady state + BK | 120s |
| `estimate` | Rodar estimação Bayesiana (MCMC) | 3600s |
| `irf` | Calcular IRFs | 300s |
| `full` | Tudo (compile + estimate + irf) | 3600s |

---

## 9. Integração com Outras Skills

| Skill | Interação |
|---|---|
| `skill-geracao-dynare` | Gera `.mod` → chama esta skill para executar |
| `skill-irf-analise` | Usa `result.data['irfs']` para plotar |
| `skill-validacao-dsge` | Usa `result.data['blanchard_kahn']` para validar |
| `skill-estimacao-bayesiana-dsge` | Chama `run_model(mode='estimate')` para MCMC |
| `skill-algebra-linear-dsge` | Recebe `result.data['decision_rules']` (P/Q) |

### Exemplo: Pipeline completo entre skills

```python
# 1. Geração do .mod (skill-03)
from skill_geracao_dynare import generate_mod
mod_path = generate_mod(model_spec)
# → 'codigo_dynare/nk_brasil.mod'

# 2. Execução (skill-08)
from skill_octave_dsge import run_model
result = run_model(mod_path, mode='full')
# → DynareResult(success=True, data={...})

if result.success:
    # 3. Análise de IRFs (skill-05)
    from skill_irf_analise import plot_irfs
    plot_irfs(result.data.get('irfs', {}), periods=40)

    # 4. Validação (skill-06)
    from skill_validacao_dsge import ChecklistFinal
    ck = ChecklistFinal()
    status = ck.executar({
        'mod_gerado': True,
        'solucao_P': result.data.get('decision_rules', {}).get('ghx'),
        'solucao_Q': result.data.get('decision_rules', {}).get('ghu'),
        'bk_satisfeito': result.data.get('blanchard_kahn', {}).get('satisfeito', False),
        'irfs_coerentes': bool(result.data.get('irfs')),
    })
    print(f"Veredito: {status['veredito']}")

else:
    print(f"ERRO: {result.error_message}")
    if result.warnings:
        for w in result.warnings:
            print(f"  AVISO: {w}")
```

---

## 10. Tratamento de Erros

| Erro | Exceção | Ação sugerida |
|---|---|---|
| Octave não encontrado | `DynareNotInstalled` | Instalar GNU Octave |
| Timeout na execução | `DynareTimeoutError` | Aumentar timeout ou simplificar modelo |
| Erro sintático no `.mod` | `DynareCompilationError` | Revisar código .mod |
| Dynare não carrega | `DynareExecutionError` | Verificar `DYNARE_PATH` |
| Memória insuficiente | `DynareExecutionError` | Reduzir equações, usar pruning |
| `.mat` não gerado | `DynareResult(success=False)` | Verificar erros anteriores |
| `.mat` corrompido | `MatParseError` | Verificar versão do Dynare |

---

## Regras

### O que SEMPRE fazer

- Validar entrada: verificar se `.mod` e binário Octave existem antes de executar
- Usar `subprocess.run` com `capture_output=True` e `timeout`
- Copiar `.mod` para workspace temporário isolado (nunca executar in-place)
- Tentar parsear JSON primeiro, `.mat` como fallback
- Extrair warnings e versão do Dynare do stdout
- Reportar erros com mensagens amigáveis e acionáveis

### O que NUNCA fazer

- NUNCA executar Octave sem timeout (pode travar indefinidamente)
- NUNCA usar `shell=True` no subprocess (risco de injeção)
- NUNCA assumir que `.mat` foi gerado sem verificar
- NUNCA ignorar exit code != 0 do Octave
- NUNCA manter workspaces temporários sem limpeza (a menos em modo verbose)

### Quando algo falhar

- **Octave não encontrado**: levantar `DynareNotInstalled` com instruções de instalação
- **Timeout**: sugerir aumentar timeout ou simplificar modelo (reduzir equações, usar pruning)
- **Erro de compilação**: extrair linha com erro, sugerir revisão do `.mod`
- **BK não satisfeito**: reportar, mas não travar — o modelo ainda pode ser executado
- **`.mat` não gerado**: retornar resultado com `success=False` e mensagem descritiva
- **JSON mal formatado**: tentar fallback para `.mat`; se ambos falharem, reportar
