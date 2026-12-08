#ifndef SNEPPX_KYBER_H
#define SNEPPX_KYBER_H

#ifdef __cplusplus
extern "C"
{
#endif

#include <stddef.h>
#include <stdint.h>

#define KYBER_PUBLICKEYBYTES 1184
#define KYBER_SECRETKEYBYTES 1216
#define KYBER_CIPHERTEXTBYTES 1088
#define KYBER_SSBYTES 32
#define KYBER_K 3

#define KYBER_VARIANT_512 2
#define KYBER_VARIANT_768 3
#define KYBER_VARIANT_1024 4
    /*
     * Experimental round-3 Kyber-768-like CPA public-key encryption prototype.
     * Fixed to k=3; not byte-compatible with FIPS 203, not an ML-KEM
     * implementation, not a CCA-secure KEM, and not suitable for production
     * secrets. Only KYBER_VARIANT_768 is supported. The compact secret-key
     * format is seed || public-key, not an ML-KEM secret-key format.
     */
    int SNEPPX_kyber_keygen(uint8_t* pk, uint8_t* sk, int variant);
    int SNEPPX_kyber_encaps(uint8_t* ct, uint8_t* message, const uint8_t* pk, int variant);
    int SNEPPX_kyber_decaps(uint8_t* message, const uint8_t* ct, const uint8_t* sk, int variant);

#ifdef __cplusplus
}
#endif
#endif
