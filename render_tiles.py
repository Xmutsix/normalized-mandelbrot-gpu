"""Sample-major tile scheduling for deterministic progressive accumulation."""

class TileSchedule:
    def __init__(self, width, height, samples, tile_size):
        if any(type(v) is not int or v <= 0 for v in (width, height, samples, tile_size)):
            raise ValueError('Размеры, число выборок и размер плитки должны быть положительными')
        self.width, self.height, self.samples, self.tile_size = width, height, samples, tile_size
        self.columns = (width + tile_size - 1) // tile_size
        self.rows = (height + tile_size - 1) // tile_size
        self.tiles_per_sample = self.columns * self.rows
        self.index = 0

    @property
    def total(self):
        return self.tiles_per_sample * self.samples

    @property
    def done(self):
        return self.index >= self.total

    def current(self):
        if self.done: raise StopIteration
        sample, index = divmod(self.index, self.tiles_per_sample)
        row, col = divmod(index, self.columns)
        x, y = col * self.tile_size, row * self.tile_size
        tile = (x, y, min(self.tile_size, self.width-x), min(self.tile_size, self.height-y))
        return sample, tile, index == self.tiles_per_sample-1

    def advance(self):
        if self.done: raise StopIteration
        self.index += 1
