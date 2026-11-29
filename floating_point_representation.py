
import struct

def floating_point_representation(number):
    packed = struct.pack('!f', number)
    binary = ''.join(format(byte, '08b') for byte in packed)

    sign = binary[0]
    exponent = binary[1:9]
    mantissa = binary[9:]

    return {
        "Number": number,
        "Binary": binary,
        "Sign": sign,
        "Exponent": exponent,
        "Mantissa": mantissa
    }


number = 10.5

result = floating_point_representation(number)

print("FLOATING POINT REPRESENTATION")
print("Number:", result["Number"])
print("32-bit Binary:", result["Binary"])
print("Sign Bit:", result["Sign"])
print("Exponent:", result["Exponent"])
print("Mantissa:", result["Mantissa"])
