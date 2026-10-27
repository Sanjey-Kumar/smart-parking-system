"""Release timed demo bookings, including recorded arrivals, at their end time."""
from datetime import datetime


def expire_bookings(cursor, now=None):
    """Apply expiry within the caller's transaction. Return completed count."""
    now = now or datetime.now()
    cursor.execute(
        "SELECT id, slot_id FROM reservations WHERE status = 'active' "
        "AND booking_end IS NOT NULL AND booking_end <= %s ORDER BY id FOR UPDATE",
        (now,),
    )
    expired = cursor.fetchall()
    if not expired:
        return 0
    for booking in expired:
        cursor.execute(
            "UPDATE parking_entries SET status = 'completed', exit_time = %s "
            "WHERE reservation_id = %s AND status = 'inside'",
            (now, booking["id"]),
        )
        cursor.execute(
            "UPDATE reservations SET status = 'completed' WHERE id = %s AND status = 'active'",
            (booking["id"],),
        )
    for slot_id in sorted({row["slot_id"] for row in expired}):
        cursor.execute("SELECT id FROM parking_slots WHERE id = %s FOR UPDATE", (slot_id,))
        cursor.fetchall()
        cursor.execute(
            "SELECT r.vehicle_number, r.customer_name, "
            "(SELECT COUNT(*) FROM parking_entries e WHERE e.reservation_id=r.id "
            "AND e.status='inside') AS inside_count "
            "FROM reservations r WHERE r.slot_id=%s AND r.status='active' "
            "AND (r.booking_end IS NULL OR r.booking_end > %s) "
            "ORDER BY inside_count DESC, r.booking_start, r.id FOR UPDATE",
            (slot_id, now),
        )
        remaining = cursor.fetchall()
        if remaining:
            booking = remaining[0]
            status = 'occupied' if booking['inside_count'] else 'reserved'
            vehicle, source = booking['vehicle_number'], booking['customer_name']
        else:
            status, vehicle, source = 'available', None, 'Booking expiry override'
        cursor.execute(
            "UPDATE parking_slots SET status=%s, vehicle_number=%s, reserved_by=%s, "
            "reserved_at=%s WHERE id=%s",
            (status, vehicle, source, now, slot_id),
        )
    return len(expired)
