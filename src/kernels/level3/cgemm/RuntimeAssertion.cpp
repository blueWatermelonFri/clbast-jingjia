#include <cstdarg>
#include <cstdio>
#include <stdexcept>

#include "RuntimeAssertion.hpp"

using namespace utility;

#if defined(__cpp_lib_source_location)

const char *SourceLocationSupport::FormatMsg(const char *kind)
{
	static char FmtBuffer[MaxFmtLength + 1];
	std::fill_n(FmtBuffer, sizeof(FmtBuffer), '\0');
	std::snprintf(FmtBuffer, sizeof(FmtBuffer) - 1,
				  "%s[%s:%ld] in \n\t '%s':\n\t\t reason '%s'.", kind,
				  _Loc.file_name(), static_cast<long>(_Loc.line()),
				  _Loc.function_name(), DefualtErrorMsg);
	return FmtBuffer;
}

const char *SourceLocationSupport::FormatMsgWith(const char *kind,
												 const char *content)
{
	static char FmtBuffer[MaxFmtLength + 1];
	std::fill_n(FmtBuffer, sizeof(FmtBuffer), '\0');
	std::snprintf(FmtBuffer, sizeof(FmtBuffer) - 1,
				  "%s[%s:%ld] in \n\t '%s':\n\t\t reason '%s'.", kind,
				  _Loc.file_name(), static_cast<long>(_Loc.line()),
				  _Loc.function_name(), content);
	return FmtBuffer;
}

SourceLocationSupport::SourceLocationSupport(const std::source_location loc)
	: _Loc(loc)
{
}

#else
const char *SourceLocationSupport::FormatMsg(const char *kind)
{
	static char FmtBuffer[MaxFmtLength + 1];
	std::fill_n(FmtBuffer, sizeof(FmtBuffer), '\0');
	std::snprintf(FmtBuffer, sizeof(FmtBuffer) - 1, "%s:\n\t\t reason '%s'.",
				  kind, DefualtErrorMsg);
	return FmtBuffer;
}

const char *SourceLocationSupport::FormatMsgWith(const char *kind,
												 const char *content)
{
	static char FmtBuffer[MaxFmtLength + 1];
	std::fill_n(FmtBuffer, sizeof(FmtBuffer), '\0');
	std::snprintf(FmtBuffer, sizeof(FmtBuffer) - 1, "%s:\n\t\t reason '%s'.",
				  kind, content);
	return FmtBuffer;
}

SourceLocationSupport::SourceLocationSupport() {}
#endif

#if defined(__cpp_lib_source_location)
RuntimeContract::RuntimeContract(const std::source_location loc)
	: SourceLocationSupport(loc)
{
}
#else
RuntimeContract::RuntimeContract() : SourceLocationSupport() {}
#endif



void RuntimeContract::Error() { throw std::runtime_error(FormatMsg("ERROR")); }

void RuntimeContract::ErrorIf(bool ena)
{
	if (ena) {
		throw std::runtime_error(FormatMsg("ERROR"));
	}
}


void RuntimeContract::ErrorMsg(const char *msg)
{
	auto expt = FormatMsgWith("ERROR", msg);
	throw std::runtime_error(expt);
}

bool RuntimeContract::Assert(bool cond)
{
	if (cond) {
		return true;
	} else {
		throw std::runtime_error(FormatMsg("ASSERTION"));
	}
}

bool RuntimeContract::AssertIf(bool enable, bool cond)
{
	if (enable) {
		if (cond) {
			return true;
		} else {
			throw std::runtime_error(FormatMsg("CONDITIONAL ASSERTION"));
		}
	} else {
		return true;
	}
}




char RuntimeContract::FmtBuffer[RuntimeContract::MaxFmtLength];