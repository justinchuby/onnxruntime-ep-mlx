uint index = thread_position_in_grid.x;
long destination = long(slot[0]);
if (destination < 0) destination += WIDTH;
uint row = (index / INNER) % WIDTH;
uint update_index = (index / (WIDTH * INNER)) * INNER + index % INNER;
if (long(row) == destination) {
    y[index] = ADD ? WT(float(source[index]) + float(updates[update_index])) : updates[update_index];
} else {
    y[index] = source[index];
}
