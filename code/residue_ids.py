"""Keep PDB residue identity separate from tensor/sequence positions."""

STANDARD_AA = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
}


def residue_key(residue):
    """A chain-local key; chain ID remains the outer dictionary key."""
    return (residue.id[1], residue.id[2].strip())


def is_sequence_residue(residue):
    return residue.id[0] == ' ' and residue.get_resname() in STANDARD_AA


def is_structure_residue(residue):
    return is_sequence_residue(residue) and 'CA' in residue
