"""分子图表示与特征化（RDKit 主路径 + 纯 Python 兜底）。

升级点：从手写 SMILES 子集解析改为 RDKit，特征从 18 维扩到 34 维，
补上杂化态、氢原子数、成环标记、氢键供受体——这些是手写解析器拿不到的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch

try:  # RDKit 存在则走工业级解析
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:  # pragma: no cover
    HAS_RDKIT = False

ELEMENTS: List[str] = ["C", "N", "O", "F", "Si", "S", "P", "Cl", "Br", "I", "B", "*", "other"]
ELEM_INDEX: Dict[str, int] = {e: i for i, e in enumerate(ELEMENTS)}
HYBRIDIZATIONS: List[str] = ["S", "SP", "SP2", "SP3", "UNSPECIFIED"]
HYB_INDEX: Dict[str, int] = {h: i for i, h in enumerate(HYBRIDIZATIONS)}

BOND_TYPES: List[str] = ["single", "double", "triple", "aromatic", "periodic"]
BOND_DIM = len(BOND_TYPES)
MAX_DEGREE = 4
MAX_H = 4

ATOM_DIM = len(ELEMENTS) + 1 + (MAX_DEGREE + 1) + 1 + 1 + len(HYBRIDIZATIONS) + (MAX_H + 1) + 1 + 1 + 1


@dataclass
class AtomSpec:
    """与解析器无关的原子描述，合成器与 RDKit 都产出这个。"""

    element: str = "C"
    aromatic: bool = False
    charge: int = 0
    degree: int = 0
    is_port: bool = False
    hybridization: str = "SP3"
    n_h: int = 0
    in_ring: bool = False
    donor: bool = False
    acceptor: bool = False


@dataclass
class Graph:
    """周期图：节点特征、边索引、边类型。"""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    meta: dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    def to_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x, self.edge_index, self.edge_type

    def count(self, element: str) -> int:
        idx = ELEM_INDEX.get(element)
        return int(self.x[:, idx].sum().item()) if idx is not None else 0

    def n_aromatic(self) -> int:
        return int(self.x[:, len(ELEMENTS)].sum().item())

    def n_rings(self) -> int:
        n = self.num_nodes
        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        cycles = 0
        src, dst = self.edge_index[0].tolist(), self.edge_index[1].tolist()
        types = self.edge_type.tolist()
        seen = set()
        for i, j, t in zip(src, dst, types):
            if t == 4 or (j, i) in seen:
                continue
            seen.add((i, j))
            ri, rj = find(i), find(j)
            if ri == rj:
                cycles += 1
            else:
                parent[ri] = rj
        return cycles


def _atom_vector(spec: AtomSpec) -> torch.Tensor:
    v = torch.zeros(ATOM_DIM)
    v[ELEM_INDEX.get(spec.element, ELEM_INDEX["other"])] = 1.0
    base = len(ELEMENTS)
    v[base] = 1.0 if spec.aromatic else 0.0
    v[base + 1 + min(spec.degree, MAX_DEGREE)] = 1.0
    v[base + 1 + (MAX_DEGREE + 1)] = float(spec.charge)
    v[base + 1 + (MAX_DEGREE + 1) + 1] = 1.0 if spec.is_port else 0.0
    v[base + 1 + (MAX_DEGREE + 1) + 1 + 1 + HYB_INDEX.get(spec.hybridization, 4)] = 1.0
    v[base + 1 + (MAX_DEGREE + 1) + 1 + 1 + len(HYBRIDIZATIONS) + min(spec.n_h, MAX_H)] = 1.0
    v[-3] = 1.0 if spec.in_ring else 0.0
    v[-2] = 1.0 if spec.donor else 0.0
    v[-1] = 1.0 if spec.acceptor else 0.0
    return v


def build_graph(specs: Sequence[AtomSpec], bonds: Sequence[Tuple[int, int, int]], periodic: bool = True) -> Graph:
    """从原子/键描述构建图。`periodic=True` 时把两个 `*` 端口连成假想键。"""
    specs = list(specs)
    bonds = list(bonds)
    if periodic:
        ports = [i for i, s in enumerate(specs) if s.is_port]
        if len(ports) == 2:
            bonds.append((ports[0], ports[1], 4))

    x = torch.stack([_atom_vector(s) for s in specs]) if specs else torch.zeros(0, ATOM_DIM)
    src, dst, etype = [], [], []
    for i, j, t in bonds:
        src += [i, j]
        dst += [j, i]
        etype += [t, t]
    if not src:
        return Graph(x, torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    return Graph(x, torch.tensor([src, dst], dtype=torch.long), torch.tensor(etype, dtype=torch.long))


_BOND_MAP = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
} if HAS_RDKIT else {}

_DONOR = Chem.MolFromSmarts("[N,O,S;!H0]") if HAS_RDKIT else None
_ACCEPTOR = Chem.MolFromSmarts("[N,O;!+1;!+2]") if HAS_RDKIT else None


def from_smiles(smiles: str, periodic: bool = True) -> Graph:
    """RDKit 解析重复单元 SMILES。必须恰好含两个 `*` 端口。"""
    if not HAS_RDKIT:
        raise RuntimeError("未安装 RDKit，无法解析 SMILES。请 pip install rdkit")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit 无法解析: {smiles!r}")

    donors = {m[0] for m in mol.GetSubstructMatches(_DONOR)} if _DONOR else set()
    acceptors = {m[0] for m in mol.GetSubstructMatches(_ACCEPTOR)} if _ACCEPTOR else set()

    specs: List[AtomSpec] = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        specs.append(
            AtomSpec(
                element="*" if z == 0 else atom.GetSymbol(),
                aromatic=atom.GetIsAromatic(),
                charge=atom.GetFormalCharge(),
                degree=atom.GetDegree(),
                is_port=(z == 0),
                hybridization=atom.GetHybridization().name if atom.GetHybridization() else "UNSPECIFIED",
                n_h=atom.GetTotalNumHs(),
                in_ring=atom.IsInRing(),
                donor=atom.GetIdx() in donors,
                acceptor=atom.GetIdx() in acceptors,
            )
        )
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _BOND_MAP.get(b.GetBondType(), 0)) for b in mol.GetBonds()]
    if sum(1 for s in specs if s.is_port) != 2:
        raise ValueError("重复单元必须恰好包含两个 `*` 连接端口")
    return build_graph(specs, bonds, periodic=periodic)


def polymer_from_smiles(smiles: str) -> Graph:
    return from_smiles(smiles, periodic=True)


def molecule_graph(smiles: str) -> Graph:
    """任意分子：0 个端口（普通单体）或 2 个端口（重复单元）。

    共聚物数据里的 monoA/monoB 是带反应基团的「未聚合单体」，没有 `*`。
    对这类分子不做周期闭环，其余特征与重复单元完全一致，因此可以共用编码器。
    """
    if not HAS_RDKIT:
        raise RuntimeError("未安装 RDKit，无法解析 SMILES。")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit 无法解析: {smiles!r}")
    donors = {m[0] for m in mol.GetSubstructMatches(_DONOR)} if _DONOR else set()
    acceptors = {m[0] for m in mol.GetSubstructMatches(_ACCEPTOR)} if _ACCEPTOR else set()
    specs: List[AtomSpec] = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        specs.append(
            AtomSpec(
                element="*" if z == 0 else atom.GetSymbol(),
                aromatic=atom.GetIsAromatic(),
                charge=atom.GetFormalCharge(),
                degree=atom.GetDegree(),
                is_port=(z == 0),
                hybridization=atom.GetHybridization().name if atom.GetHybridization() else "UNSPECIFIED",
                n_h=atom.GetTotalNumHs(),
                in_ring=atom.IsInRing(),
                donor=atom.GetIdx() in donors,
                acceptor=atom.GetIdx() in acceptors,
            )
        )
    n_ports = sum(1 for s in specs if s.is_port)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _BOND_MAP.get(b.GetBondType(), 0)) for b in mol.GetBonds()]
    return build_graph(specs, bonds, periodic=(n_ports == 2))
