uint index = thread_position_in_grid.x;
long destination = long(slot[0]);
if (destination < 0) destination += WIDTH;
uint row = (index / INNER) % WIDTH;
uint update_index = (index / (WIDTH * INNER)) * INNER + index % INNER;
y[index] = long(row) == destination ? updates[update_index] : source[index];
