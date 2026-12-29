-- Synthetic-only data: 10 bookings, 3 technicians and 4 wait-list customers.
-- Fixed demo IDs make this seed safe to re-run.
INSERT INTO customers (id, name, phone, language) VALUES
  ('demo_c01','Demo Customer 01','+910000000001','en'),
  ('demo_c02','Demo Customer 02','+910000000002','hi'),
  ('demo_c03','Demo Customer 03','+910000000003','en'),
  ('demo_c04','Demo Customer 04','+910000000004','hi'),
  ('demo_c05','Demo Customer 05','+910000000005','en'),
  ('demo_c06','Demo Customer 06','+910000000006','hi'),
  ('demo_c07','Demo Customer 07','+910000000007','en'),
  ('demo_c08','Demo Customer 08','+910000000008','hi'),
  ('demo_c09','Demo Customer 09','+910000000009','en'),
  ('demo_c10','Demo Customer 10','+910000000010','hi'),
  ('demo_w01','Waitlist Customer 01','+910000000011','en'),
  ('demo_w02','Waitlist Customer 02','+910000000012','hi'),
  ('demo_w03','Waitlist Customer 03','+910000000013','en'),
  ('demo_w04','Waitlist Customer 04','+910000000014','hi')
ON CONFLICT (id) DO NOTHING;

INSERT INTO technicians (id, name) VALUES
  ('demo_t1','Technician 1'), ('demo_t2','Technician 2'), ('demo_t3','Technician 3')
ON CONFLICT (id) DO NOTHING;

INSERT INTO visits (id, customer_id, service_date, slot_start, slot_end, technician_id, status) VALUES
  ('demo_v01','demo_c01',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '09:00',(CURRENT_DATE + 1)::timestamp + TIME '10:00','demo_t1','booked'),
  ('demo_v02','demo_c02',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '11:00',(CURRENT_DATE + 1)::timestamp + TIME '12:00','demo_t1','booked'),
  ('demo_v03','demo_c03',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '13:00',(CURRENT_DATE + 1)::timestamp + TIME '14:00','demo_t1','booked'),
  ('demo_v04','demo_c04',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '15:00',(CURRENT_DATE + 1)::timestamp + TIME '16:00','demo_t1','booked'),
  ('demo_v05','demo_c05',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '09:00',(CURRENT_DATE + 1)::timestamp + TIME '10:00','demo_t2','booked'),
  ('demo_v06','demo_c06',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '11:00',(CURRENT_DATE + 1)::timestamp + TIME '12:00','demo_t2','booked'),
  ('demo_v07','demo_c07',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '13:00',(CURRENT_DATE + 1)::timestamp + TIME '14:00','demo_t2','booked'),
  ('demo_v08','demo_c08',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '09:00',(CURRENT_DATE + 1)::timestamp + TIME '10:00','demo_t3','booked'),
  ('demo_v09','demo_c09',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '11:00',(CURRENT_DATE + 1)::timestamp + TIME '12:00','demo_t3','booked'),
  ('demo_v10','demo_c10',CURRENT_DATE + 1,(CURRENT_DATE + 1)::timestamp + TIME '13:00',(CURRENT_DATE + 1)::timestamp + TIME '14:00','demo_t3','booked')
ON CONFLICT (id) DO NOTHING;

INSERT INTO waiting_list (id, customer_id, service_date, priority) VALUES
  ('demo_wl01','demo_w01',CURRENT_DATE + 1,1),
  ('demo_wl02','demo_w02',CURRENT_DATE + 1,2),
  ('demo_wl03','demo_w03',CURRENT_DATE + 1,3),
  ('demo_wl04','demo_w04',CURRENT_DATE + 1,4)
ON CONFLICT (id) DO NOTHING;

-- Demonstrate two cancellations which free slots for wait-list offers.
UPDATE visits SET status='cancelled' WHERE id IN ('demo_v03','demo_v08');

SELECT t.name AS technician, v.slot_start, c.name AS customer, v.status
FROM visits v
JOIN technicians t ON t.id=v.technician_id
JOIN customers c ON c.id=v.customer_id
WHERE v.service_date=CURRENT_DATE + 1
ORDER BY t.name, v.slot_start;
