from .addition import Adder
from .carry import CarryChain
from .columns import ColumnReducer
from .division import Divider, NewtonReciprocal
from .limbs import Comparator, Trimmer
from .modular import ModularExponentiator
from .multiplication import Multiplier, NTTMultiplier, SchoolbookMultiplier
from .ntt import NTT
from .power import Exponentiator
from .utils import int_to_gpu


class GPUBigInt:
    # Not shared between threads or streams: the parts own mutable scratch buffers.
    def __init__(self, max_bits=1_000_000):
        self.one = int_to_gpu(1)
        self.trimmer = Trimmer()
        self.comparator = Comparator()
        self.chain = CarryChain(self.trimmer, (max_bits + 31) // 32)
        self.adder = Adder(self.chain)
        self.ntt = NTT()
        self.reducer = ColumnReducer(self.chain)
        self.multiplier = Multiplier(
            SchoolbookMultiplier(self.chain), NTTMultiplier(self.reducer, self.ntt), self.reducer)
        self.exponentiator = Exponentiator(self.multiplier, self.chain)
        reciprocal = NewtonReciprocal(self.multiplier)
        self.divider = Divider(self.adder, self.multiplier, self.chain,
                               self.trimmer, self.comparator, reciprocal)
        self.modular_exponentiator = ModularExponentiator(
            self.adder, self.multiplier, self.trimmer, self.comparator, reciprocal)

    def add(self, a, b):
        return self.adder.add(a, b)

    def sub(self, a, b):
        return self.adder.sub(a, b)

    def mul(self, a, b):
        return self.multiplier.mul(a, b)

    def divmod(self, a, b):
        return self.divider.divmod(a, b)

    def add_trimmed(self, a, b):
        return self.adder.add_trimmed(a, b)

    def difference_trimmed(self, a, b):
        return self.adder.difference_trimmed(a, b)

    def mul_trimmed(self, a, b):
        return self.chain.trim(self.multiplier.mul(a, b))

    def pow_trimmed(self, base, exp):
        return self.exponentiator.pow_trimmed(base, exp)

    def pow_mod_trimmed(self, residue, exp, modulus):
        return self.modular_exponentiator.pow_trimmed(residue, exp, modulus)

    def trim(self, limbs):
        return self.trimmer.trim(limbs)

    def compare(self, a, b):
        return self.comparator.compare(a, b)
