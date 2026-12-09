from .addition import Adder
from .carry import CarryResolver
from .columns import ColumnReducer
from .division import Divider, NewtonReciprocal
from .limbs import Comparator, Trimmer
from .modular import ModularExponentiator
from .multiplication import Multiplier, NTTMultiplier, SchoolbookMultiplier
from .ntt import NTT
from .power import Exponentiator
from .runtime import Scratch
from .utils import int_to_gpu


class GPUBigInt:
    # Not shared between threads or streams: the parts own mutable scratch buffers.
    def __init__(self, max_bits=1_000_000):
        self.one = int_to_gpu(1)
        self.trimmer = Trimmer()
        self.comparator = Comparator()
        carries = CarryResolver(self.trimmer, (max_bits + 31) // 32)
        self.adder = Adder(carries, self.trimmer)
        self.ntt = NTT()
        self.reducer = ColumnReducer(carries)
        # Not one buffer per user: schoolbook and sharded products never overlap.
        columns = Scratch()
        self.multiplier = Multiplier(
            SchoolbookMultiplier(self.reducer, columns),
            NTTMultiplier(self.reducer, self.ntt),
            self.reducer, columns)
        self.exponentiator = Exponentiator(self.multiplier, self.trimmer)
        reciprocal = NewtonReciprocal(self.adder, self.multiplier)
        self.divider = Divider(
            self.adder, self.multiplier, self.trimmer, self.comparator, reciprocal)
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

    def sub_trimmed(self, a, b):
        return self.adder.sub_trimmed(a, b)

    def mul_trimmed(self, a, b):
        return self.multiplier.mul_trimmed(a, b)

    def pow_trimmed(self, base, exp):
        return self.exponentiator.pow_trimmed(base, exp)

    def pow_mod_trimmed(self, residue, exp, modulus):
        return self.modular_exponentiator.pow_trimmed(residue, exp, modulus)

    def trim(self, limbs):
        return self.trimmer.trim(limbs)

    def compare(self, a, b):
        return self.comparator.compare(a, b)
