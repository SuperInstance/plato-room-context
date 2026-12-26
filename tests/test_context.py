"""Tests for the room context module."""
import plato_room_context
from plato_room_context import ContextSignal, RoomContext, RoomState
from plato_room_context.context import (
    MAX_SIGNALS,
    QUIET_AFTER_SECONDS,
    STORM_ACTIVITY_THRESHOLD,
    STORM_INHABITANT_THRESHOLD,
)


class FakeClock:
    """A clock that only moves when a test tells it to."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_room(room_id: str = "room-1", start: float = 1000.0):
    clock = FakeClock(start)
    return RoomContext(room_id, clock=clock), clock


class TestInitialState:
    def test_new_room_has_no_inhabitants(self):
        ctx, _ = make_room()
        assert ctx.inhabitants == []

    def test_new_room_has_no_signals(self):
        ctx, _ = make_room()
        assert ctx.stats["signals"] == 0

    def test_new_room_is_empty(self):
        ctx, _ = make_room()
        assert ctx.state == RoomState.EMPTY

    def test_new_room_has_no_activity(self):
        ctx, _ = make_room()
        assert ctx.stats["activity"] == 0

    def test_new_room_reports_its_id(self):
        ctx, _ = make_room("kitchen")
        assert ctx.stats["room"] == "kitchen"


class TestEnter:
    def test_enter_returns_a_message(self):
        ctx, _ = make_room("kitchen")
        assert ctx.enter("alice") == "alice entered kitchen"

    def test_enter_adds_an_inhabitant(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        assert ctx.inhabitants == ["alice"]

    def test_enter_makes_the_room_active(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        assert ctx.state == RoomState.ACTIVE

    def test_enter_counts_activity(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        assert ctx.stats["activity"] == 1

    def test_entering_twice_does_not_duplicate_the_inhabitant(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.enter("alice")
        assert ctx.inhabitants == ["alice"]

    def test_entering_twice_still_counts_activity(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.enter("alice")
        assert ctx.stats["activity"] == 2

    def test_inhabitants_are_returned_in_a_stable_order(self):
        ctx, _ = make_room()
        ctx.enter("zoe")
        ctx.enter("adam")
        ctx.enter("mika")
        assert ctx.inhabitants == ["adam", "mika", "zoe"]

    def test_inhabitants_returns_a_copy(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        inhabitants = ctx.inhabitants
        inhabitants.append("mallory")
        assert ctx.inhabitants == ["alice"]


class TestLeave:
    def test_leave_returns_a_message(self):
        ctx, _ = make_room("kitchen")
        ctx.enter("alice")
        assert ctx.leave("alice") == "alice left kitchen"

    def test_leave_removes_the_inhabitant(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.leave("alice")
        assert ctx.inhabitants == []

    def test_room_is_empty_after_the_last_inhabitant_leaves(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.leave("alice")
        assert ctx.state == RoomState.EMPTY

    def test_leave_counts_activity(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.leave("alice")
        assert ctx.stats["activity"] == 2

    def test_leaving_an_unknown_agent_is_harmless(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        message = ctx.leave("ghost")
        assert "ghost" in message
        assert ctx.inhabitants == ["alice"]

    def test_leave_without_any_inhabitant_keeps_the_room_empty(self):
        ctx, _ = make_room()
        ctx.leave("ghost")
        assert ctx.state == RoomState.EMPTY

    def test_room_is_active_again_when_someone_returns(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.leave("alice")
        ctx.enter("bob")
        assert ctx.state == RoomState.ACTIVE


class TestSignals:
    def test_signal_returns_a_signal(self):
        ctx, _ = make_room()
        sig = ctx.signal("sensor", "motion")
        assert isinstance(sig, ContextSignal)
        assert sig.source == "sensor"
        assert sig.signal_type == "motion"

    def test_signal_without_data_has_empty_data(self):
        ctx, _ = make_room()
        assert ctx.signal("sensor", "motion").data == {}

    def test_signal_with_none_data_has_empty_data(self):
        ctx, _ = make_room()
        assert ctx.signal("sensor", "motion", None).data == {}

    def test_signal_keeps_the_data_it_was_given(self):
        ctx, _ = make_room()
        assert ctx.signal("sensor", "motion", {"level": 3}).data == {"level": 3}

    def test_signal_stores_a_copy_of_the_data(self):
        ctx, _ = make_room()
        payload = {"level": 3}
        sig = ctx.signal("sensor", "motion", payload)
        payload["level"] = 9
        assert sig.data == {"level": 3}

    def test_signal_counts_activity(self):
        ctx, _ = make_room()
        ctx.signal("sensor", "motion")
        assert ctx.stats["activity"] == 1

    def test_signal_is_counted_in_stats(self):
        ctx, _ = make_room()
        ctx.signal("sensor", "motion")
        ctx.signal("sensor", "noise")
        assert ctx.stats["signals"] == 2

    def test_signals_are_capped(self):
        ctx, _ = make_room()
        for i in range(MAX_SIGNALS + 20):
            ctx.signal("sensor", f"signal-{i}")
        assert ctx.stats["signals"] == MAX_SIGNALS

    def test_the_oldest_signals_are_the_ones_dropped(self):
        ctx, _ = make_room()
        for i in range(MAX_SIGNALS + 5):
            ctx.signal("sensor", f"signal-{i}")
        assert ctx._signals[0].signal_type == "signal-5"

    def test_signal_uses_the_injected_clock(self):
        ctx, clock = make_room(start=500.0)
        sig = ctx.signal("sensor", "motion")
        assert sig.timestamp == 500.0
        clock.advance(10)
        assert ctx.signal("sensor", "motion").timestamp == 510.0

    def test_signal_keeps_the_room_active(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.signal("sensor", "motion")
        assert ctx.state == RoomState.ACTIVE


class TestQuietRoom:
    def test_room_is_not_quiet_before_the_threshold(self):
        ctx, clock = make_room()
        ctx.enter("alice")
        clock.advance(QUIET_AFTER_SECONDS - 1)
        assert ctx.state == RoomState.ACTIVE

    def test_room_becomes_quiet_after_the_threshold(self):
        ctx, clock = make_room()
        ctx.enter("alice")
        clock.advance(QUIET_AFTER_SECONDS + 1)
        assert ctx.state == RoomState.QUIET

    def test_quiet_room_is_reported_in_stats(self):
        ctx, clock = make_room()
        ctx.enter("alice")
        clock.advance(QUIET_AFTER_SECONDS + 1)
        assert ctx.stats["state"] == "quiet"

    def test_activity_makes_a_quiet_room_active_again(self):
        ctx, clock = make_room()
        ctx.enter("alice")
        clock.advance(QUIET_AFTER_SECONDS + 1)
        assert ctx.state == RoomState.QUIET
        ctx.enter("bob")
        assert ctx.state == RoomState.ACTIVE

    def test_an_empty_room_stays_empty_however_long_it_is_idle(self):
        ctx, clock = make_room()
        clock.advance(QUIET_AFTER_SECONDS * 10)
        assert ctx.state == RoomState.EMPTY


class TestStormRoom:
    def _busy_room(self):
        ctx, clock = make_room()
        for i in range(4):
            ctx.enter(f"agent-{i}")
        for i in range(STORM_ACTIVITY_THRESHOLD + 1):
            ctx.signal("sensor", "noise")
        return ctx, clock

    def test_busy_room_with_many_inhabitants_is_a_storm(self):
        ctx, _ = self._busy_room()
        assert ctx.state == RoomState.STORM

    def test_storm_is_reported_in_stats(self):
        ctx, _ = self._busy_room()
        assert ctx.stats["state"] == "storm"

    def test_storm_needs_more_than_the_inhabitant_threshold(self):
        ctx, clock = make_room()
        for i in range(STORM_INHABITANT_THRESHOLD):
            ctx.enter(f"agent-{i}")
        for i in range(STORM_ACTIVITY_THRESHOLD + 1):
            ctx.signal("sensor", "noise")
        assert ctx.state == RoomState.ACTIVE

    def test_storm_needs_more_than_the_activity_threshold(self):
        ctx, _ = make_room()
        for i in range(4):
            ctx.enter(f"agent-{i}")
        assert ctx.stats["activity"] <= STORM_ACTIVITY_THRESHOLD
        assert ctx.state == RoomState.ACTIVE

    def test_quiet_wins_over_storm_once_the_room_goes_silent(self):
        ctx, clock = self._busy_room()
        assert ctx.state == RoomState.STORM
        clock.advance(QUIET_AFTER_SECONDS + 1)
        assert ctx.state == RoomState.QUIET


class TestStats:
    def test_stats_contains_the_expected_keys(self):
        ctx, _ = make_room()
        assert set(ctx.stats) == {
            "room",
            "inhabitants",
            "signals",
            "state",
            "activity",
        }

    def test_stats_counts_inhabitants(self):
        ctx, _ = make_room()
        ctx.enter("alice")
        ctx.enter("bob")
        assert ctx.stats["inhabitants"] == 2

    def test_stats_state_is_a_string(self):
        ctx, _ = make_room()
        assert isinstance(ctx.stats["state"], str)

    def test_stats_returns_a_fresh_mapping(self):
        ctx, _ = make_room()
        stats = ctx.stats
        stats["inhabitants"] = 99
        assert ctx.stats["inhabitants"] == 0


class TestIndependence:
    def test_rooms_do_not_share_inhabitants(self):
        first, _ = make_room("first")
        second, _ = make_room("second")
        first.enter("alice")
        assert first.inhabitants == ["alice"]
        assert second.inhabitants == []

    def test_rooms_do_not_share_signals(self):
        first, _ = make_room("first")
        second, _ = make_room("second")
        first.signal("sensor", "motion")
        assert first.stats["signals"] == 1
        assert second.stats["signals"] == 0


class TestPackage:
    def test_package_exports_the_public_api(self):
        assert set(plato_room_context.__all__) == {
            "RoomContext",
            "RoomState",
            "ContextSignal",
        }

    def test_package_exposes_a_version(self):
        assert isinstance(plato_room_context.__version__, str)
        assert plato_room_context.__version__

    def test_exported_names_are_importable(self):
        assert RoomContext is plato_room_context.RoomContext
        assert RoomState is plato_room_context.RoomState
        assert ContextSignal is plato_room_context.ContextSignal

    def test_room_state_values(self):
        assert RoomState.ACTIVE.value == "active"
        assert RoomState.QUIET.value == "quiet"
        assert RoomState.EMPTY.value == "empty"
        assert RoomState.STORM.value == "storm"

    def test_context_signal_defaults_to_a_timestamp(self):
        sig = ContextSignal(source="sensor", signal_type="motion", data={})
        assert isinstance(sig.timestamp, float)
        assert sig.timestamp > 0
