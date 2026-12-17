package io.github.naimul011.faceapp

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class PairingTest {
    private val fp = "ab".repeat(32)

    @Test fun readsAPairingLink() = assertEquals(
        Pairing("https://192.168.1.5:8443", "secret", fp),
        Pairing.parse(" faceapp://pair?url=https%3A%2F%2F192.168.1.5%3A8443&token=secret&fp=$fp\n"),
    )

    @Test fun rejectsEverythingElse() = listOf(
        "", "hello", "https://example.com",
        "faceapp://pair?url=https%3A%2F%2Fa&fp=$fp", // no token
        "faceapp://pair?url=http%3A%2F%2Fa&token=t&fp=$fp", // not encrypted
        "faceapp://pair?url=https%3A%2F%2Fa&token=t&fp=short",
    ).forEach { assertNull(it, Pairing.parse(it)) }
}
