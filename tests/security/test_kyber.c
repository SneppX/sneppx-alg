#include "cryptographic_random_generator.h"
#include "kyber.h"
#include "test_gtest.h"
#include <stdio.h>
#include <string.h>

/* Local self-parity only; not an ML-KEM/FIPS 203 KAT or CCA-security test. */
TEST(test_kyber, suite)
{
    uint8_t pk[KYBER_PUBLICKEYBYTES], sk[KYBER_SECRETKEYBYTES];
    uint8_t ct[KYBER_CIPHERTEXTBYTES], message1[KYBER_SSBYTES], message2[KYBER_SSBYTES];

    if (SNEPPX_kyber_keygen(pk, sk, KYBER_VARIANT_768) != 0)
        FAIL() << "experimental Kyber-768 keygen failed";
    if (SNEPPX_kyber_encaps(ct, message1, pk, KYBER_VARIANT_768) != 0)
        FAIL() << "experimental Kyber-768 CPA encryption failed";
    if (SNEPPX_kyber_decaps(message2, ct, sk, KYBER_VARIANT_768) != 0)
        FAIL() << "experimental Kyber-768 CPA decryption failed";
    if (memcmp(message1, message2, KYBER_SSBYTES) != 0)
        FAIL() << "experimental Kyber-768 CPA self-parity mismatch";

    uint8_t pk_guard[3] = {0xA5, 0x11, 0x5A};
    uint8_t sk_guard[3] = {0xC3, 0x22, 0x3C};
    uint8_t ct_guard[3] = {0x96, 0x33, 0x69};
    uint8_t msg_guard[3] = {0xF0, 0x44, 0x0F};

    if (SNEPPX_kyber_keygen(&pk_guard[1], &sk_guard[1], KYBER_VARIANT_512) != -1 ||
        SNEPPX_kyber_keygen(&pk_guard[1], &sk_guard[1], KYBER_VARIANT_1024) != -1 ||
        SNEPPX_kyber_encaps(&ct_guard[1], &msg_guard[1], &pk_guard[1], KYBER_VARIANT_512) != -1 ||
        SNEPPX_kyber_decaps(&msg_guard[1], &ct_guard[1], &sk_guard[1], KYBER_VARIANT_1024) != -1)
        FAIL() << "unsupported Kyber parameter sets must fail";
    if (pk_guard[0] != 0xA5 || pk_guard[1] != 0x11 || pk_guard[2] != 0x5A ||
        sk_guard[0] != 0xC3 || sk_guard[1] != 0x22 || sk_guard[2] != 0x3C ||
        ct_guard[0] != 0x96 || ct_guard[1] != 0x33 || ct_guard[2] != 0x69 ||
        msg_guard[0] != 0xF0 || msg_guard[1] != 0x44 || msg_guard[2] != 0x0F)
        FAIL() << "unsupported variants modified undersized output buffers";
}
