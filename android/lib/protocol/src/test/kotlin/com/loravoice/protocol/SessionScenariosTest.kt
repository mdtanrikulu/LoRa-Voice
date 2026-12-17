package com.loravoice.protocol

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue

/** Section 8 of the specification, point 3. */
class SessionScenariosTest {
    private data class Sent(val atMillis: Long, val to: NodeId, val payload: String)

    @Test
    fun `every scenario passes`() {
        val scenarios = Contract.load("session-scenarios.json").objects("scenarios")
        assertTrue(scenarios.isNotEmpty())
        scenarios.forEach(::run)
    }

    private fun run(scenario: JsonObject) {
        val session = ProfileSession(
            localNode = scenario.node("local_node"),
            modelId = scenario.long("model_id").toInt(),
            ownProfile = scenario.profile("own_profile_hex"),
            sharing = sharing(scenario.getValue("sharing")),
        )
        scenario.objects("steps").forEachIndexed { index, step ->
            val where = "${scenario.string("name")}, step $index"
            val now = step.millis("at")
            val reaction = when (val event = step.string("event")) {
                "text" -> {
                    Reaction(send = session.onText(step.node("from"), now) { step.millis("jitter") })
                }

                "packet" -> {
                    session.onPacket(step.node("from"), step.node("to"), step.hex("payload_hex"), now)
                }

                "share" -> {
                    session.sharing = sharing(step.getValue("sharing"))
                    Reaction()
                }

                "record" -> {
                    session.ownProfile = step.profile("own_profile_hex")
                    Reaction()
                }

                else -> {
                    error("no test for $event")
                }
            }
            val expect = step.getValue("expect").jsonObject
            assertEquals(
                expect.objects("sends").map { Sent(it.millis("at"), it.node("to"), it.string("payload_hex")) },
                listOfNotNull(reaction.send).map { Sent(it.atMillis, it.to, it.packet.toByteArray().toHexString()) },
                where,
            )
            assertEquals(
                if ("cancels" in
                    expect
                ) {
                    expect.array("cancels").map { NodeId(it.jsonPrimitive.long.toInt()) }
                } else {
                    emptyList()
                },
                listOfNotNull(reaction.cancelRequestTo),
                where,
            )
            assertEquals(emptySet(), expect.keys - setOf("sends", "cancels", "voice"), where)
            if ("voice" in expect) {
                val voice = expect.getValue("voice").takeUnless { it is JsonNull }?.jsonPrimitive?.long
                assertEquals(voice?.toInt(), session.voiceOf(step.node("from"), now)?.id, where)
            }
        }
    }

    private fun sharing(value: JsonElement): Sharing = when {
        value is JsonArray -> Sharing.Only(value.map { NodeId(it.jsonPrimitive.long.toInt()) }.toSet())
        value.jsonPrimitive.content == "everyone" -> Sharing.Everyone
        value.jsonPrimitive.content == "nobody" -> Sharing.Nobody
        else -> error("no test for sharing with $value")
    }

    private fun JsonObject.profile(key: String): VoiceProfile? = getValue(key).takeUnless { it is JsonNull }
        ?.let { assertIs<VoiceProfile>(ControlPacket.parse(it.jsonPrimitive.content.hexToByteArray())) }

    private fun JsonElement.node(key: String) = NodeId(long(key).toInt())

    /** Exact, where going through a binary fraction would turn 30.9 s into 30899 ms. */
    private fun JsonElement.millis(key: String): Long = BigDecimal(string(key)).movePointRight(3).longValueExact()
}
