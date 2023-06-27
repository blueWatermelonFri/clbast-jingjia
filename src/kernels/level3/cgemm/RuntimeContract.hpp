#pragma once

#include <version>
#if defined(__cpp_lib_source_location)
#include <source_location>
#endif

#if defined(__cpp_lib_optional)
#include <optional>
#endif

#include <string>

namespace utility {
#if defined(__cpp_lib_source_location)
struct SourceLocationSupport {
	static constexpr auto MaxFmtLength = 512;
	static constexpr auto DefualtErrorMsg = "unknown error.";

	std::source_location _Loc;

	const char *FormatMsg(const char *kind);
	const char *FormatMsgWith(const char *kind, const char *content);
	SourceLocationSupport(
		const std::source_location loc = std::source_location::current());
};
#else
struct SourceLocationSupport {
	static constexpr auto MaxFmtLength = 1024 * 10;
	static constexpr auto DefualtErrorMsg = "unknown error.";

	const char *FormatMsg(const char *kind);
	const char *FormatMsgWith(const char *kind, const char *content);
	SourceLocationSupport();
};
#endif

// helper class for runtime check.
class RuntimeContract : SourceLocationSupport {
	static constexpr auto MaxFmtLength = 1024;
	static char FmtBuffer[MaxFmtLength];

public:
#if defined(__cpp_lib_source_location)
	RuntimeContract(
		const std::source_location loc = std::source_location::current());
#else
	RuntimeContract();
#endif

	template <class... Args>
	std::string FormatPattern(const char *pat, Args... args)
	{
		std::fill_n(FmtBuffer, MaxFmtLength, '\0');
		std::snprintf(FmtBuffer, MaxFmtLength, pat, args...);
		return std::string(FmtBuffer);
	}

	std::string FormatPattern(const char *pat) { return std::string(pat); }

	[[noreturn]] void Error();
	// void Error(const char *pat...);

	[[noreturn]] void ErrorMsg(const char *msg);

	template <class... Args>
	[[noreturn]] void Error(const char *pat, Args... args)
	{
		auto msg = FormatPattern(pat, args...);
		ErrorMsg(msg.data());
	}

	void ErrorIf(bool);
	// void ErrorIf(bool, const char *pat...);

	template <class... Args>
	void ErrorIf(bool enable, const char *pat, Args... args)
	{
		if (enable)
			Error(pat, args...);
	}

	bool Assert(bool cond);
	// bool Assert(bool cond, const char *pat...);

	template <class... Args>
	bool Assert(bool cond, const char *pat, Args... args)
	{
		if (cond) {
			return true;
		} else {
			Error(pat, args...);
			return false;
		}
	}

	bool AssertIf(bool enable, bool cond);

	template <class... Args>
	bool AssertIf(bool enable, bool cond, const char *pat, Args... args)
	{
		if (enable) {
			if (cond) {
				return true;
			} else {
				Error("CONDITIONAL-ASSERTION");
			}
		} else {
			return true;
		}
	}

	bool Unexpected(bool cond)
	{
		Assert(!cond, "unexpected condition state.");
		return !cond;
	}

	template <class VType>
	VType Ensure(VType &&val, bool cond)
	{
		Assert(cond, "value check failed");
		return val;
	}

	template <class VType>
	VType Ensure(VType &&val, bool cond, const char *category)
	{
		Assert(cond, category);
		return val;
	}

	template <class VType>
	VType EnsureNotNull(VType &&val)
	{
		Assert(val, "value cannot be null.");
		return val;
	}

	template <class VType>
	VType EnsureDyncast(VType &&val)
	{
		Assert(val, "dynamic cast failed.");
		return val;
	}

	template <class T, class S>
	T *EnsureDynType(S val)
	{
		auto cast = dynamic_cast<T *>(val);
		Assert(cast, "dynamic cast failed.");
		return cast;
	}

	template <class Container>
	long EnsureWithinContainerRange(long i, const Container &container)
	{
		Assert(i >= 0, "index cannot be negative.");
		Assert(i < (long)container.size(), "index out of range.");
		return i;
	}

	long EnsureWithinIndexRange(long i, long emax)
	{
		Assert(i >= 0, "index cannot be negative.");
		Assert(i < emax, "index out of range.");
		return i;
	}

	template <class VType, class KType>
	VType EnsureExpect(VType &&val, KType &&expect)
	{
		Assert(val == expect, "value expectation not met.");
		return val;
	}

	template <class VType, class KType, class JType>
	VType EnsureExpect(VType &&val, KType &&eval, JType &&expect)
	{
		Assert(eval == expect,
			   "[ENSURE-EXPECT] evaluated value expectation not met.");
		return val;
	}

	template <class VType, class KType, class... FmtArgs>
	VType EnsureExpectFmt(VType &&val, KType &&expect, const char *fmt,
						  FmtArgs &&...args)
	{
		Assert(val == expect, fmt, args...);
		return val;
	}

	template <class VType, class KType, class JType, class... FmtArgs>
	VType EnsureExpectEvalFmt(VType &&val, KType &&eval, JType &&expect,
							  const char *fmt, FmtArgs &&...args)
	{
		Assert(eval == expect, fmt, args...);
		return val;
	}

	template <class VType, class KType>
	VType EnsureNot(VType &&val, KType &&expect)
	{
		Assert(val != expect, "[ENSURE-NOT] value expectation not met.");
		return val;
	}

	template <class Val>
	Val EnsureAny(Val &&val)
	{
		Error("[ENSURE-ANY] none of candidate value matches expectation.");
		return val;
	}

#if defined(__cpp_lib_optional)
	template <class OValue>
	auto EnsureOptional(const std::optional<OValue> &v)
	{
		Assert(v.has_value(), "optional construct does not have a value.");
		return v.value();
	}
#endif

	template <class Val, class First, class... Options>
	Val EnsureAny(Val &&val, First &&fr, Options &&...opts)
	{
		if (val == fr) {
			return val;
		} else {
			return EnsureAny(val, opts...);
		}
	}

#define EnumClassName(p) (#p)
	template <class VType>
	VType EnumValueOutOfRange(VType &&v, const char *eclass = nullptr)
	{
		Error("value [%d] is not within enum range [%s].", static_cast<int>(v),
			  eclass ? eclass : "unspecified");
	}
};
}  // namespace utility
