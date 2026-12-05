"""BCH helpers shared by encode_image.py, decode_image.py and detector.py."""
import bchlib

BCH_POLYNOMIAL = 137
BCH_BITS = 5

# bchlib 0.x exposes decode_inplace() and takes (polynomial, t); bchlib 2.x replaced both.
LEGACY_BCHLIB = hasattr(bchlib.BCH, 'decode_inplace')


def create_bch():
    if LEGACY_BCHLIB:
        return bchlib.BCH(BCH_POLYNOMIAL, BCH_BITS)
    return bchlib.BCH(BCH_BITS, prim_poly=BCH_POLYNOMIAL)


def decode_packet(bch, packet):
    """Correct a received packet (data bytes followed by ECC bytes).

    Returns (data, bitflips); bitflips is -1 if no code word lies within BCH_BITS errors of the packet.
    """
    data, ecc = packet[:-bch.ecc_bytes], packet[-bch.ecc_bytes:]
    if LEGACY_BCHLIB:
        bitflips = bch.decode_inplace(data, ecc)
    else:
        bitflips = bch.decode(data, ecc)
        if bitflips != -1:
            bch.correct(data, ecc)
    if bitflips != -1:
        # The code is shortened: the last ECC byte has unused bits, and the library can report a "correction" that is
        # not a code word within BCH_BITS of what was received. Re-encode the result and compare the used bits.
        word = bytes(data) + bytes(bch.encode(bytes(data)))
        unused_bits = 8 * bch.ecc_bytes - bch.ecc_bits
        difference = (int.from_bytes(word, 'big') ^ int.from_bytes(bytes(packet), 'big')) >> unused_bits
        if bin(difference).count('1') > BCH_BITS:
            bitflips = -1
    return data, bitflips
