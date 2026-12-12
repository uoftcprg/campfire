#include <getopt.h>
#include <linux/mempolicy.h>
#include <omp.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

static void say(const char* format, ...) {
	va_list arguments;

	va_start(arguments, format);
	fputs("campfire: ", stderr);
	vfprintf(stderr, format, arguments);
	fputc('\n', stderr);
	va_end(arguments);
}

[[noreturn]] static void die(const char* format, ...) {
	va_list arguments;

	va_start(arguments, format);
	fputs("campfire: ", stderr);
	vfprintf(stderr, format, arguments);
	fputc('\n', stderr);
	va_end(arguments);
	exit(1);
}

static double now() {
	auto t = std::chrono::steady_clock::now().time_since_epoch();

	return std::chrono::duration<double>(t).count();
}

struct Treeplex {
	std::vector<int> parent;
	std::vector<int> infoset;
};

struct Matrix {
	std::vector<int64_t> start;
	std::vector<int> index;
	std::vector<double> value;
	std::vector<double> table;
	int shift = 24;
};

struct Game {
	Treeplex treeplex[2];
	Matrix payoff[2];
};

static uint64_t little(const unsigned char* bytes, int k) {
	uint64_t x = 0;

	while (k--)
		x = x << 8 | bytes[k];

	return x;
}

struct Zip {
	struct Member {
		uint64_t offset;
		uint64_t size;
		int method;
	};

	std::string path;
	std::map<std::string, Member> members;

	explicit Zip(const char* path) : path(path) {
		FILE* file = fopen(path, "rb");

		if (!file)
			die("cannot open %s", path);

		auto read = [&](void* out, size_t n) {
			if (fread(out, 1, n, file) != n)
				die("cannot read %s", path);
		};

		fseeko(file, 0, SEEK_END);

		uint64_t end = ftello(file);
		uint64_t k = std::min<uint64_t>(end, 65557);
		std::vector<unsigned char> tail(k);

		fseeko(file, end - k, SEEK_SET);
		read(tail.data(), k);

		int64_t e = k - 22;

		while (e >= 0 && little(&tail[e], 4) != 0x06054b50)
			--e;

		if (e < 0)
			die("%s: not a zip file", path);

		uint64_t count = little(&tail[e + 10], 2);
		uint64_t directory = little(&tail[e + 16], 4);

		if (e >= 20 && little(&tail[e - 20], 4) == 0x07064b50) {
			unsigned char z[56];

			fseeko(file, little(&tail[e - 12], 8), SEEK_SET);
			read(z, 56);

			if (little(z, 4) != 0x06064b50)
				die("%s: bad zip64 record", path);

			count = little(z + 32, 8);
			directory = little(z + 48, 8);
		}

		fseeko(file, directory, SEEK_SET);

		for (uint64_t i = 0; i < count; ++i) {
			unsigned char h[46];

			read(h, 46);

			if (little(h, 4) != 0x02014b50)
				die("%s: bad central directory", path);

			std::string name(little(h + 28, 2), 0);
			std::vector<unsigned char> extra(little(h + 30, 2));
			std::vector<unsigned char> comment(little(h + 32, 2));
			uint64_t size = little(h + 20, 4);
			uint64_t offset = little(h + 42, 4);
			size_t p = 0;

			read(name.data(), name.size());
			read(extra.data(), extra.size());
			read(comment.data(), comment.size());

			while (p + 4 <= extra.size()) {
				int id = little(&extra[p], 2);
				const unsigned char* q = extra.data() + p + 4;

				p += 4 + little(&extra[p + 2], 2);

				if (id != 1)
					continue;

				if (little(h + 24, 4) == 0xffffffff)
					q += 8;

				if (size == 0xffffffff) {
					size = little(q, 8);
					q += 8;
				}

				if (offset == 0xffffffff)
					offset = little(q, 8);
			}

			members[name] = {offset, size, (int)little(h + 10, 2)};
		}

		for (auto& [name, member] : members) {
			unsigned char h[30];

			fseeko(file, member.offset, SEEK_SET);
			read(h, 30);

			if (little(h, 4) != 0x04034b50)
				die("%s: bad local header", path);

			int name_size = little(h + 26, 2);
			int extra_size = little(h + 28, 2);

			member.offset += 30 + name_size + extra_size;

			if (member.method != 0 && member.method != 8)
				die("%s: unsupported compression", path);
		}

		fclose(file);
	}
};

struct Npy {
	FILE* file;
	Zip::Member member;
	z_stream z{};
	std::vector<unsigned char> buffer = std::vector<unsigned char>(1 << 22);
	uint64_t left;
	char kind;
	int size;
	int64_t count = 1;

	Npy(const Zip& zip, const std::string& name) {
		auto it = zip.members.find(name);

		if (it == zip.members.end())
			die("%s: no %s", zip.path.c_str(), name.c_str());

		file = fopen(zip.path.c_str(), "rb");
		member = it->second;
		left = member.size;
		fseeko(file, member.offset, SEEK_SET);

		if (member.method == 8 && inflateInit2(&z, -MAX_WBITS) != Z_OK)
			die("zlib failure");

		unsigned char magic[10];

		read(magic, 10);

		if (memcmp(magic, "\x93NUMPY", 6))
			die("%s: not npy", name.c_str());

		uint64_t length = little(magic + 8, 2);

		if (magic[6] > 1) {
			unsigned char more[2];

			read(more, 2);
			length |= little(more, 2) << 16;
		}

		std::string header(length, 0);

		read(header.data(), length);

		size_t d = header.find(':', header.find("descr"));

		d = header.find('\'', d) + 1;

		if (header[d] == '>')
			die("%s: big-endian data", name.c_str());

		kind = header[d + 1];
		size = atoi(&header[d + 2]);

		size_t s = header.find('(', header.find("shape")) + 1;
		std::string shape = header.substr(s, header.find(')', s) - s);

		for (const char* p = shape.c_str(); *p;) {
			char* end;
			long long k = strtoll(p, &end, 10);

			if (end == p)
				break;

			count *= k;
			p = end + strspn(end, ", ");
		}
	}

	~Npy() {
		if (member.method == 8)
			inflateEnd(&z);

		fclose(file);
	}

	void read(void* out, size_t n) {
		if (member.method == 0) {
			if (n > left || fread(out, 1, n, file) != n)
				die("truncated npz member");

			left -= n;

			return;
		}

		for (auto* p = (unsigned char*)out; n;) {
			size_t k = std::min<size_t>(n, 1 << 30);

			z.next_out = p;
			z.avail_out = k;

			while (z.avail_out) {
				if (!z.avail_in)
					refill();

				int r = inflate(&z, Z_NO_FLUSH);

				if (r == Z_STREAM_END && z.avail_out)
					die("truncated npz member");

				if (r != Z_OK && r != Z_STREAM_END)
					die("corrupt npz member");
			}

			p += k;
			n -= k;
		}
	}

	void refill() {
		size_t m = std::min<uint64_t>(left, buffer.size());

		if (fread(buffer.data(), 1, m, file) != m)
			die("truncated npz member");

		left -= m;
		z.next_in = buffer.data();
		z.avail_in = m;
	}

	template<typename S, typename T>
	void convert(T* out, int64_t n) {
		std::vector<S> in(std::min<int64_t>(n, 1 << 20));

		for (int64_t i = 0; i < n; i += in.size()) {
			int64_t k = std::min<int64_t>(n - i, in.size());

			read(in.data(), k * sizeof(S));
			std::copy(in.begin(), in.begin() + k, out + i);
		}
	}

	template<typename T>
	void get(T* out, int64_t n) {
		char want = std::is_floating_point_v<T> ? 'f' : 'i';

		if (kind == want && size == sizeof(T))
			return read(out, n * sizeof(T));

		switch (kind * 16 + size) {
		case 'i' * 16 + 1:
			return convert<int8_t>(out, n);
		case 'i' * 16 + 2:
			return convert<int16_t>(out, n);
		case 'i' * 16 + 4:
			return convert<int32_t>(out, n);
		case 'i' * 16 + 8:
			return convert<int64_t>(out, n);
		case 'u' * 16 + 1:
			return convert<uint8_t>(out, n);
		case 'u' * 16 + 2:
			return convert<uint16_t>(out, n);
		case 'u' * 16 + 4:
			return convert<uint32_t>(out, n);
		case 'f' * 16 + 4:
			return convert<float>(out, n);
		case 'f' * 16 + 8:
			return convert<double>(out, n);
		default:
			die("unsupported dtype %c%d", kind, size);
		}
	}

	template<typename T>
	std::vector<T> all() {
		std::vector<T> out(count);

		get(out.data(), count);

		return out;
	}
};

static void encode(Matrix& m, int64_t columns) {
	std::vector<double>& table = m.table;
	int64_t n = m.value.size();
	int shift = 24;
	bool ok = true;

	while (columns > (int64_t)1 << shift)
		++shift;

	size_t cap = (size_t)1 << (32 - shift);

#pragma omp parallel reduction(&& : ok)
	{
		std::vector<double> seen;

#pragma omp for
		for (int64_t e = 0; e < n; ++e) {
			if (!ok)
				continue;

			double v = m.value[e];
			auto i = std::lower_bound(seen.begin(), seen.end(), v);

			if (i == seen.end() || *i != v) {
				ok = seen.size() < cap && !std::isnan(v);
				seen.insert(i, v);
			}
		}

#pragma omp critical
		table.insert(table.end(), seen.begin(), seen.end());
	}

	std::sort(table.begin(), table.end());
	table.erase(std::unique(table.begin(), table.end()), table.end());

	if (!ok || table.size() > cap || !n) {
		table.clear();

		return;
	}

	m.shift = shift;

#pragma omp parallel for
	for (int64_t e = 0; e < n; ++e) {
		double v = m.value[e];
		auto i = std::lower_bound(table.begin(), table.end(), v);
		unsigned code = i - table.begin();

		m.index[e] |= code << shift;
	}

	std::vector<double>().swap(m.value);
}

static Matrix matrix(
		int64_t rows,
		const std::vector<int>& row,
		const std::vector<int>& column,
		const std::vector<double>& value,
		double sign
) {
	Matrix m;
	int64_t n = row.size();

	m.start.assign(rows + 1, 0);

	for (int r : row)
		++m.start[r + 1];

	for (int64_t r = 0; r < rows; ++r)
		m.start[r + 1] += m.start[r];

	std::vector<int64_t> next(m.start.begin(), m.start.end() - 1);

	m.index.resize(n);
	m.value.resize(n);

	for (int64_t e = 0; e < n; ++e) {
		int64_t k = next[row[e]]++;

		m.index[k] = column[e];
		m.value[k] = sign * value[e];
	}

	return m;
}

static Game load(const char* sfps_path, const char* us_path) {
	Game g;
	Zip sfps(sfps_path);

	auto array = [&](int i) {
		std::string name = "arr_" + std::to_string(i) + ".npy";

		return Npy(sfps, name).all<int>();
	};

	for (int p = 0; p < 2; ++p) {
		Treeplex& T = g.treeplex[p];

		T.parent = array(2 * p);
		T.infoset = array(2 * p + 1);

		int J = T.parent.size() - 1;
		int S = T.infoset.size() - 1;

		if (J < 0 || S < 0)
			die("player %d: no treeplex", p + 1);

		for (int j = 1; j <= J; ++j)
			if (T.parent[j] < 0 || T.parent[j] > S)
				die("player %d: bad treeplex", p + 1);

		for (int s = 1; s <= S; ++s)
			if (T.infoset[s] < 0 || T.infoset[s] > J)
				die("player %d: bad treeplex", p + 1);
	}

	Zip us(us_path);
	std::vector<int64_t> shape = Npy(us, "shape.npy").all<int64_t>();
	int64_t rows = g.treeplex[0].infoset.size();
	int64_t columns = g.treeplex[1].infoset.size();

	if (shape.size() != 2 || shape[0] != rows || shape[1] != columns)
		die("payoff matrix shape does not match the sequence counts");

	std::vector<int> row;
	std::vector<int> column;
	std::vector<double> value;
	std::thread c([&] { column = Npy(us, "col.npy").all<int>(); });
	std::thread v([&] { value = Npy(us, "data.npy").all<double>(); });

	row = Npy(us, "row.npy").all<int>();
	c.join();
	v.join();

	if (column.size() != row.size() || value.size() != row.size())
		die("inconsistent payoff matrix arrays");

	for (size_t e = 0; e < row.size(); ++e)
		if (row[e] < 0 || row[e] >= rows || column[e] < 0 || column[e] >= columns)
			die("payoff entry out of range");

	g.payoff[0] = matrix(rows, row, column, value, 1);
	g.payoff[1] = matrix(columns, column, row, value, -1);

	return g;
}

struct Parameters {
	double prediction;
	double alpha[2];
	double beta[2];
	double gamma[2];
	double n = 0;
};

struct Clock {
	double t;
	double weights;
	double fraction;
	double positive;
	double negative;
};

static double discount(double t, double a) {
	return std::isinf(a) ? a > 0 : 1 / (1 + pow(t, -a));
}

static double schedule(const double* p, double fraction) {
	return p[0] == p[1] ? p[0] : p[0] + (p[1] - p[0]) * fraction;
}

static void advance(Clock& k, const Parameters& q) {
	double t = k.t += 1;
	double f = q.n > 0 ? t / q.n : 0;

	k.weights = k.weights * pow((t - 1) / t, schedule(q.gamma, f)) + 1;
	k.fraction = 1 / k.weights;
	k.positive = discount(t, schedule(q.alpha, f));
	k.negative = discount(t, schedule(q.beta, f));
}

struct Player {
	std::vector<int> first;
	std::vector<int> id;
	std::vector<int> child;
	std::vector<int> parent;
	std::vector<int> depth;
	std::vector<double> g;
	std::vector<double> x;
	std::vector<double> average;
	std::vector<double> b;
	std::vector<double> R;
	std::vector<double> Q;
	std::vector<double> V;
	std::vector<double> M;
	std::vector<double> W;
	std::vector<double> best;
};

static void group(
		const std::vector<int>& key,
		int n,
		std::vector<int>& at,
		std::vector<int>& item
) {
	at.assign(n + 1, 0);
	item.resize(key.size());

	for (size_t i = 1; i < key.size(); ++i)
		++at[key[i] + 1];

	for (int k = 0; k < n; ++k)
		at[k + 1] += at[k];

	std::vector<int> next(at.begin(), at.end() - 1);

	for (size_t i = 1; i < key.size(); ++i)
		item[next[key[i]]++] = i;
}

static void layout(Player& P, const Treeplex& T, int p) {
	int J = T.parent.size() - 1;
	int S = T.infoset.size() - 1;
	std::vector<int> action_at;
	std::vector<int> action;
	std::vector<int> child_at;
	std::vector<int> child;
	std::vector<int> order;
	std::vector<int> from;

	group(T.infoset, J + 1, action_at, action);
	group(T.parent, S + 1, child_at, child);

	auto expand = [&](int s, int k) {
		for (int e = child_at[s]; e < child_at[s + 1]; ++e) {
			order.push_back(child[e]);
			from.push_back(k);
		}

		P.child.push_back(order.size());
	};

	P.id = {0};
	P.parent = {0};
	P.b = {1};
	P.child = {0};
	expand(0, 0);
	P.depth = {0, (int)order.size()};

	for (size_t o = 0; o < order.size(); ++o) {
		int j = order[o];
		int actions = action_at[j + 1] - action_at[j];

		if (o == (size_t)P.depth.back())
			P.depth.push_back(order.size());

		if (!actions)
			die("player %d: infoset %d has no actions", p + 1, j);

		P.first.push_back(P.id.size());

		for (int e = action_at[j]; e < action_at[j + 1]; ++e) {
			int k = P.id.size();

			P.id.push_back(action[e]);
			P.parent.push_back(from[o]);
			P.b.push_back(1.0 / actions);
			expand(action[e], k);
		}
	}

	P.first.push_back(P.id.size());

	if (order.empty())
		P.depth = {0};

	if ((int)order.size() != J)
		die("player %d: unreachable infosets", p + 1);

	P.g.assign(S + 1, 0);
	P.x.assign(S + 1, 0);
	P.x[0] = 1;
	P.average = P.x;
	P.R.assign(P.id.size(), 0);
	P.Q.assign(P.id.size(), 0);
	P.M.assign(P.id.size(), 0);
	P.V.assign(J, 0);
	P.W.assign(J, 0);
}

static double value(const Matrix& m, int64_t e) {
	return m.table.size() ? m.table[(unsigned)m.index[e] >> m.shift] : m.value[e];
}

static int column(const Matrix& m, int64_t e) {
	return m.table.size() ? m.index[e] & ((1u << m.shift) - 1) : m.index[e];
}

struct Solver {
	Player player[2];
	Matrix payoff[2];
	Parameters parameters;
	bool alternate;
	Clock clock{};
	int64_t nonzeros;

	Solver(Game& game, const Parameters& parameters, bool alternate)
			: parameters(parameters), alternate(alternate) {
		for (int p = 0; p < 2; ++p) {
			layout(player[p], game.treeplex[p], p);
			payoff[p] = std::move(game.payoff[p]);
			encode(payoff[p], game.treeplex[!p].infoset.size());
		}

		nonzeros = payoff[0].index.size();

		if (payoff[0].table.size())
			say(
				"%zu distinct payoffs, stored as %d-bit codes",
				payoff[0].table.size(),
				32 - payoff[0].shift
			);

		int64_t size = nonzeros + player[0].id.size() + player[1].id.size();

		omp_set_num_threads(std::min<int64_t>(omp_get_max_threads(), 1 + size / 65536));

		strategy(player[0]);
		strategy(player[1]);
	}

	void product(int p, const std::vector<double>& in) {
		const Matrix& m = payoff[p];
		std::vector<double>& out = player[p].g;
		int64_t rows = out.size();

#pragma omp parallel for
		for (int64_t r = 0; r < rows; ++r) {
			double sum = 0;

			for (int64_t e = m.start[r]; e < m.start[r + 1]; ++e)
				sum += value(m, e) * in[column(m, e)];

			out[r] = sum;
		}
	}

	void update(Player& P, int j, bool best) {
		double lambda = parameters.prediction;
		bool predict = lambda != 0 && !best;
		int a0 = P.first[j];
		int a1 = P.first[j + 1];
		double v = best ? -INFINITY : 0;
		double vm = 0;
		double sum = 0;

		for (int a = a0; a < a1; ++a) {
			double u = P.g[P.id[a]];
			double m = u;

			for (int i = P.child[a]; i < P.child[a + 1]; ++i) {
				u += P.V[i];

				if (predict)
					m += P.W[i];
			}

			P.Q[a] = u;
			v = best ? std::max(v, u) : v + P.b[a] * u;

			if (predict) {
				P.M[a] = m;
				vm += P.b[a] * m;
			}
		}

		P.V[j] = v;

		if (best)
			return;

		for (int a = a0; a < a1; ++a) {
			int i = P.id[a];
			double u = P.Q[a];
			double m = predict ? P.M[a] : 0;
			double r = u - v;
			double d = m - vm;

			P.average[i] += clock.fraction * (P.x[i] - P.average[i]);

			if (fabs(r) <= 0x1p-45 * fabs(u))
				r = 0;

			if (fabs(d) <= 0x1p-45 * fabs(m))
				d = 0;

			double z = P.R[a] + r;

			z *= z > 0 ? clock.positive : clock.negative;
			P.R[a] = z;
			z = std::max(z + lambda * d, 0.0);
			sum += z;
			P.Q[a] = z;
		}

		vm = 0;

		for (int a = a0; a < a1; ++a) {
			P.b[a] = sum > 0 ? P.Q[a] / sum : 1.0 / (a1 - a0);

			if (predict)
				vm += P.b[a] * P.M[a];
		}

		if (predict)
			P.W[j] = vm;
	}

	void updates(Player& P, bool best) {
		for (int d = P.depth.size() - 2; d >= 0; --d) {
			int j0 = P.depth[d];
			int j1 = P.depth[d + 1];

#pragma omp parallel for
			for (int j = j0; j < j1; ++j)
				update(P, j, best);
		}
	}

	void strategy(Player& P) {
		for (size_t d = 0; d + 1 < P.depth.size(); ++d) {
			int k0 = P.first[P.depth[d]];
			int k1 = P.first[P.depth[d + 1]];

#pragma omp parallel for
			for (int k = k0; k < k1; ++k)
				P.x[P.id[k]] = P.x[P.id[P.parent[k]]] * P.b[k];
		}
	}

	void iterate() {
		advance(clock, parameters);

		if (!alternate)
			for (int p = 0; p < 2; ++p)
				product(p, player[!p].x);

		for (int p = 0; p < 2; ++p) {
			if (alternate)
				product(p, player[!p].x);

			updates(player[p], false);
			strategy(player[p]);
		}
	}

	double exploitability(bool current = false) {
		double e = 0;

		for (int p = 0; p < 2; ++p) {
			Player& P = player[p];
			const Player& O = player[!p];
			int roots = P.depth.size() > 1 ? P.depth[1] : 0;

			product(p, current ? O.x : O.average);
			updates(P, true);
			e += P.g[0];

			for (int j = 0; j < roots; ++j)
				e += P.V[j];
		}

		return e / 2;
	}

	void restart(bool current) {
		clock = {};

		for (Player& P : player) {
			int J = P.first.size() - 1;

#pragma omp parallel for
			for (int j = 0; j < J; ++j) {
				int a0 = P.first[j];
				int a1 = P.first[j + 1];
				double reach = P.average[P.id[P.parent[a0]]];
				double positive = 0;

				for (int a = a0; a < a1; ++a)
					positive += std::max(P.R[a], 0.0);

				for (int a = a0; a < a1; ++a) {
					double b = P.b[a];

					if (!current && reach > 0)
						b = P.average[P.id[a]] / reach;

					P.R[a] = positive * b;
					P.b[a] = b;
				}
			}

			strategy(P);
		}
	}

	void save(bool current) {
		for (Player& P : player)
			P.best = current ? P.x : P.average;
	}

	void restore() {
		for (Player& P : player)
			P.average = P.best;
	}
};

static const double I = INFINITY;

struct Algorithm {
	const char* name;
	Parameters parameters;
	bool alternate;
};

static const Algorithm algorithms[] = {
	{"cfr", {0, {I, I}, {I, I}, {0, 0}}, false},
	{"cfr+", {0, {I, I}, {-I, -I}, {1, 1}}, true},
	{"lcfr", {0, {1, 1}, {1, 1}, {1, 1}}, true},
	{"dcfr", {0, {1.5, 1.5}, {0, 0}, {2, 2}}, true},
	{"pcfr", {1, {I, I}, {I, I}, {0, 0}}, false},
	{"pcfr+", {1, {I, I}, {-I, -I}, {2, 2}}, true},
	{"pdcfr+", {1, {2.3, 2.3}, {-I, -I}, {5, 5}}, true},
	{"hs-dcfr", {0, {1, 4}, {-1, -3}, {30, 25}}, true},
	{"hs-pcfr+", {1, {I, I}, {-I, -I}, {30, 25}}, true},
	{"hpcfr+", {0.5, {I, I}, {-I, -I}, {2, 2}}, true},
};

static const char help[] =
	"usage: campfire [options] sfps us\n"
	"  -a, --algorithm NAME  cfr, cfr+, lcfr, dcfr, pcfr, pcfr+ (the\n"
	"                        default), pdcfr+, hs-dcfr, hs-pcfr+, hpcfr+\n"
	"  -t, --iterations N    iterations (default 1000; -1: until -e)\n"
	"  -e, --epsilon E       stop once the exploitability is at most E\n"
	"  -c, --check N         exploitability every N iterations\n"
	"                        (default 100 with -e or --restart)\n"
	"      --alpha A, --beta B, --gamma G, --prediction L\n"
	"                        the algorithm's parameters (X:Y goes from\n"
	"                        X to Y over the iterations)\n"
	"      --alternation, --no-alternation\n"
	"      --restart[=B]     whenever the exploitability has fallen\n"
	"                        B-fold (default 2), restart from the better\n"
	"                        of the average and current strategies;\n"
	"                        outputs the best strategies\n";

[[noreturn]] static void usage() {
	fputs(help, stderr);
	exit(2);
}

static std::string number(double x) {
	char b[32];

	snprintf(b, sizeof b, "%g", x);

	return b;
}

static std::string describe(const double* p) {
	if (p[0] == p[1])
		return number(p[0]);

	return number(p[0]) + ":" + number(p[1]);
}

static void parse(const char* s, double* p) {
	char* end;

	p[0] = p[1] = strtod(s, &end);

	if (*end == ':')
		p[1] = atof(end + 1);
}

static void print(std::string& out, char tag, const std::vector<double>& v) {
	char b[32];

	out += tag;

	for (double x : v) {
		out += ' ';
		out.append(b, std::to_chars(b, b + sizeof b, x).ptr);
	}

	out += '\n';
}

int main(int argc, char** argv) {
	static const option options[] = {
		{"algorithm", 1, 0, 'a'},
		{"iterations", 1, 0, 't'},
		{"epsilon", 1, 0, 'e'},
		{"check", 1, 0, 'c'},
		{"alpha", 1, 0, 1},
		{"beta", 1, 0, 2},
		{"gamma", 1, 0, 3},
		{"prediction", 1, 0, 4},
		{"alternation", 0, 0, 5},
		{"no-alternation", 0, 0, 6},
		{"restart", 2, 0, 7},
		{"help", 0, 0, 'h'},
		{0, 0, 0, 0},
	};
	const char* name = "pcfr+";
	const char* alpha = nullptr;
	const char* beta = nullptr;
	const char* gamma = nullptr;
	const char* prediction = nullptr;
	long T = 1000;
	long check = 0;
	double epsilon = -INFINITY;
	double restart = 0;
	int alternation = -1;
	int o;

	while ((o = getopt_long(argc, argv, "a:t:e:c:h", options, 0)) != -1) {
		switch (o) {
		case 'a':
			name = optarg;
			break;
		case 't':
			T = atol(optarg);
			break;
		case 'e':
			epsilon = atof(optarg);
			break;
		case 'c':
			check = atol(optarg);
			break;
		case 1:
			alpha = optarg;
			break;
		case 2:
			beta = optarg;
			break;
		case 3:
			gamma = optarg;
			break;
		case 4:
			prediction = optarg;
			break;
		case 5:
		case 6:
			alternation = o == 5;
			break;
		case 7:
			restart = optarg ? atof(optarg) : 2;
			break;
		default:
			usage();
		}
	}

	if (argc - optind != 2 || T == 0 || T < -1)
		usage();

	if (restart && !(restart > 1))
		usage();

	const Algorithm* a = nullptr;

	for (const Algorithm& b : algorithms)
		if (!strcmp(b.name, name))
			a = &b;

	if (!a)
		die("unknown algorithm %s", name);

	Parameters parameters = a->parameters;
	bool alternate = a->alternate;

	if (alpha)
		parse(alpha, parameters.alpha);

	if (beta)
		parse(beta, parameters.beta);

	if (gamma)
		parse(gamma, parameters.gamma);

	if (prediction)
		parameters.prediction = atof(prediction);

	if (alternation >= 0)
		alternate = alternation;

	parameters.n = T;

	if (T < 0 && epsilon == -INFINITY)
		die("-t -1 needs -e");

	bool scheduled = parameters.alpha[0] != parameters.alpha[1]
		|| parameters.beta[0] != parameters.beta[1]
		|| parameters.gamma[0] != parameters.gamma[1];

	if (T < 0 && scheduled)
		die("parameters that change over the iterations need -t");

	if (T < 0)
		T = LONG_MAX;

	if ((epsilon > -INFINITY || restart) && !check)
		check = 100;

	unsigned long nodes = ~0ul;

	if (omp_get_max_threads() > 1)
		syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, &nodes, 64);

	double t0 = now();
	Game game = load(argv[optind], argv[optind + 1]);
	double t1 = now();
	Solver s(game, parameters, alternate);
	double t2 = now();
	std::string how = "alpha " + describe(parameters.alpha)
		+ ", beta " + describe(parameters.beta)
		+ ", gamma " + describe(parameters.gamma);

	if (alternate)
		how += ", alternating";

	if (parameters.prediction)
		how += ", prediction " + number(parameters.prediction);

	if (restart)
		how += ", restart " + number(restart);

	say(
		"%zu + %zu sequences, %zu + %zu infosets, depth %zu + %zu, "
		"%ld nonzeros",
		s.player[0].id.size(),
		s.player[1].id.size(),
		s.player[0].first.size() - 1,
		s.player[1].first.size() - 1,
		s.player[0].depth.size() - 1,
		s.player[1].depth.size() - 1,
		(long)s.nonzeros
	);
	say(
		"%s (%s), %d threads; load %.2f s, setup %.2f s",
		name,
		how.c_str(),
		omp_get_max_threads(),
		t1 - t0,
		t2 - t1
	);

	long t = 0;
	long restarts = 0;
	double e;
	double best = INFINITY;
	double last = NAN;

	while (t < T) {
		long k = check ? std::min(T - t, check - t % check) : T - t;

		for (long i = 0; i < k; ++i)
			s.iterate();

		t += k;

		if (!check || (t % check && t != T))
			continue;

		e = s.exploitability();

		if (restart) {
			double current = s.exploitability(true);
			bool from_current = current < e;

			e = std::min(e, current);

			if (e < best) {
				best = e;
				s.save(from_current);
			}

			if (std::isnan(last)) {
				last = e;
			} else if (e <= last / restart) {
				s.restart(from_current);
				last = e;
				++restarts;
			}

			e = best;
		}

		say(
			"%ld iterations, exploitability %.6g, %.3f s",
			t,
			e,
			now() - t2
		);

		if (e <= epsilon)
			break;
	}

	double t3 = now();

	if (restart && best < INFINITY) {
		s.restore();
		say("%ld restarts", restarts);
	}

	e = s.exploitability();

	const std::vector<double>& x = s.player[0].average;
	const std::vector<double>& g = s.player[0].g;
	const std::vector<double>& y = s.player[1].average;
	double v = 0;

	for (size_t i = 0; i < x.size(); ++i)
		v += x[i] * g[i];

	say(
		"%ld iterations in %.3f s (%.3f ms each), exploitability %.6g",
		t,
		t3 - t2,
		1e3 * (t3 - t2) / std::max(t, 1L),
		e
	);

	std::string out;

	print(out, 'v', {v});
	print(out, 'e', {e});
	print(out, 's', x);
	print(out, 's', y);
	fwrite(out.data(), 1, out.size(), stdout);

	return 0;
}
